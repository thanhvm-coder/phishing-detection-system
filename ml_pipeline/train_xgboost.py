"""From-scratch XGBoost training, validation threshold tuning, and feature importance export.

All tabular features come strictly from ``shared.feature_extractor.URLFeatureExtractor``
to guarantee zero train/serve skew. Decision thresholds are tuned exclusively on
the Validation Set using explicit NumPy metric calculations.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from ml_pipeline.config import PipelineConfig
from shared.feature_extractor import FEATURE_NAMES, URLFeatureExtractor

logger = logging.getLogger(__name__)


def assert_real_provenance(provenance_path: Path, *, allow_synthetic: bool = False) -> None:
    """Block official training on synthetic data unless explicitly permitted for tests."""
    if allow_synthetic or not provenance_path.exists():
        return
    data = json.loads(provenance_path.read_text(encoding="utf-8"))
    if bool(data.get("contains_synthetic_data", False)):
        raise ValueError(
            f"Provenance file '{provenance_path}' indicates synthetic data. "
            "Official training forbids synthetic data (GEMINI.md Section 4.1). "
            "Download real feeds with 'python -m ml_pipeline.download_data --mode real'."
        )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_arr >= threshold).astype(np.int64)

    tp = int(np.sum((y_true_int == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true_int == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true_int == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true_int == 1) & (y_pred == 0)))

    total = max(tp + fp + tn + fn, 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    recall = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1_score = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    if len(np.unique(y_true_int)) > 1:
        roc_auc = float(roc_auc_score(y_true_int, y_prob_arr))
    else:
        roc_auc = 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    min_recall: float = 0.94,
    min_accuracy: float = 0.95,
    min_f1: float = 0.95,
    grid_steps: int = 181,
) -> dict[str, Any]:
    """Search decision thresholds on Validation probabilities to satisfy KPI constraints.

    Priority tiers:
    1) Meets Recall >= min_recall, Accuracy >= min_accuracy, and F1 >= min_f1 -> max F1.
    2) Meets Recall >= min_recall -> max F1.
    3) Fallback -> max Recall, then max F1.
    """
    thresholds = np.linspace(0.05, 0.95, grid_steps)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for thr in thresholds:
        thr_val = float(round(float(thr), 6))
        metrics = compute_classification_metrics(y_true, y_prob, thr_val)
        candidates.append((thr_val, metrics))

    tier_1 = [
        item
        for item in candidates
        if item[1]["recall"] >= min_recall
        and item[1]["accuracy"] >= min_accuracy
        and item[1]["f1_score"] >= min_f1
    ]
    if tier_1:
        best_thr, best_metrics = max(
            tier_1,
            key=lambda x: (x[1]["f1_score"], x[1]["recall"], -abs(x[0] - 0.5)),
        )
        return {
            "threshold": best_thr,
            "tier_matched": "all_kpis_met",
            "validation_metrics": best_metrics,
        }

    tier_2 = [item for item in candidates if item[1]["recall"] >= min_recall]
    if tier_2:
        best_thr, best_metrics = max(
            tier_2,
            key=lambda x: (x[1]["f1_score"], x[1]["accuracy"], -abs(x[0] - 0.5)),
        )
        return {
            "threshold": best_thr,
            "tier_matched": "recall_target_met",
            "validation_metrics": best_metrics,
        }

    best_thr, best_metrics = max(
        candidates,
        key=lambda x: (x[1]["recall"], x[1]["f1_score"], x[1]["accuracy"]),
    )
    return {
        "threshold": best_thr,
        "tier_matched": "best_effort_fallback",
        "validation_metrics": best_metrics,
    }


def _extract_feature_importance(
    model: xgb.XGBClassifier,
    feature_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Map XGBoost gain importance scores back to canonical feature names."""
    booster = model.get_booster()
    raw_scores = booster.get_score(importance_type="gain")

    # XGBoost keys may be either actual column names or f0..fN depending on input type
    mapped: dict[str, float] = {name: 0.0 for name in feature_names}
    for key, score in raw_scores.items():
        score_val = float(score[0]) if isinstance(score, list) else float(score)
        if key in mapped:
            mapped[key] = score_val
        elif key.startswith("f") and key[1:].isdigit():
            idx = int(key[1:])
            if 0 <= idx < len(feature_names):
                mapped[feature_names[idx]] = score_val

    total_gain = sum(mapped.values())
    ranked = sorted(mapped.items(), key=lambda item: item[1], reverse=True)
    return [
        {
            "rank": rank_idx + 1,
            "feature": feat_name,
            "gain": float(gain_val),
            "normalized_importance": float(gain_val / total_gain) if total_gain > 0.0 else 0.0,
        }
        for rank_idx, (feat_name, gain_val) in enumerate(ranked)
    ]


def train_xgboost_model(
    *,
    processed_dir: Path,
    artifacts_dir: Path,
    provenance_path: Path,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Train XGBoost on tabular URL features, tune threshold on Val, and save artifacts."""
    assert_real_provenance(provenance_path, allow_synthetic=allow_synthetic)

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Processed train/val parquet files not found in '{processed_dir}'."
        )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    extractor = URLFeatureExtractor()
    logger.info(
        "Extracting 40 URL features for train (%d) and val (%d)...",
        len(train_df),
        len(val_df),
    )
    x_train = extractor.extract_batch(train_df["normalized_url"].tolist())
    y_train = train_df["label"].to_numpy(dtype=np.int64)

    x_val = extractor.extract_batch(val_df["normalized_url"].tolist())
    y_val = val_df["label"].to_numpy(dtype=np.int64)

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    cfg = PipelineConfig()
    xgb_cfg = cfg.xgboost
    model = xgb.XGBClassifier(
        n_estimators=xgb_cfg.n_estimators,
        max_depth=xgb_cfg.max_depth,
        learning_rate=xgb_cfg.learning_rate,
        subsample=xgb_cfg.subsample,
        colsample_bytree=xgb_cfg.colsample_bytree,
        min_child_weight=xgb_cfg.min_child_weight,
        reg_alpha=xgb_cfg.reg_alpha,
        reg_lambda=xgb_cfg.reg_lambda,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        early_stopping_rounds=xgb_cfg.early_stopping_rounds,
        random_state=xgb_cfg.random_state,
        n_jobs=xgb_cfg.n_jobs,
    )

    logger.info("Training XGBoost (scale_pos_weight=%.3f)...", scale_pos_weight)
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        verbose=False,
    )

    val_probs = model.predict_proba(x_val)[:, 1]
    threshold_result = find_optimal_threshold(
        y_val,
        val_probs,
        min_recall=cfg.kpi.min_recall,
        min_accuracy=cfg.kpi.min_accuracy,
        min_f1=cfg.kpi.min_f1,
    )

    feature_importance = _extract_feature_importance(model, FEATURE_NAMES)
    top_10 = feature_importance[:10]

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "xgboost_model.json"
    model.save_model(model_path)

    threshold_payload: dict[str, Any] = {
        "model": "xgboost",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_iteration": int(getattr(model, "best_iteration", xgb_cfg.n_estimators - 1)),
        "scale_pos_weight": scale_pos_weight,
        "decision_threshold": threshold_result["threshold"],
        "tier_matched": threshold_result["tier_matched"],
        "validation_metrics": threshold_result["validation_metrics"],
    }
    threshold_path = artifacts_dir / "xgboost_threshold.json"
    threshold_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    importance_payload: dict[str, Any] = {
        "importance_type": "gain",
        "top_10": top_10,
        "all_features": feature_importance,
    }
    importance_path = artifacts_dir / "xgboost_feature_importance.json"
    importance_path.write_text(json.dumps(importance_payload, indent=2), encoding="utf-8")

    val_m = threshold_result["validation_metrics"]
    logger.info(
        "XGBoost Val metrics @ thr=%.3f: Acc=%.4f, Prec=%.4f, Rec=%.4f, F1=%.4f, AUC=%.4f",
        threshold_result["threshold"],
        val_m["accuracy"],
        val_m["precision"],
        val_m["recall"],
        val_m["f1_score"],
        val_m["roc_auc"],
    )
    logger.info("Top 5 features: %s", [f["feature"] for f in top_10[:5]])
    return {
        "model_path": str(model_path),
        "threshold_path": str(threshold_path),
        "importance_path": str(importance_path),
        "threshold": threshold_result["threshold"],
        "validation_metrics": val_m,
        "top_10_features": top_10,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for XGBoost training."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(description="Train XGBoost phishing classifier.")
    parser.add_argument("--processed-dir", type=Path, default=defaults.processed_dir)
    parser.add_argument("--artifacts-dir", type=Path, default=defaults.artifacts_dir)
    parser.add_argument("--provenance-path", type=Path, default=defaults.provenance_path)
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow synthetic data strictly for automated unit/smoke tests.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for XGBoost training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    train_xgboost_model(
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        provenance_path=args.provenance_path,
        allow_synthetic=args.allow_synthetic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
