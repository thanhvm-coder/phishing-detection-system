"""Independent Test Set evaluation, Ensemble tuning on Validation, and metrics export.

Strictly obeys GEMINI.md rules:
- Ensemble blending weight ``alpha`` and decision threshold are tuned ONLY on
  ``val.parquet``.
- ``test.parquet`` is evaluated exactly once and all 5 mandatory KPI metrics
  (Accuracy, Precision, Recall, F1-Score, ROC-AUC) + Confusion Matrix + CPU
  latency are persisted automatically to ``ml_pipeline/results/metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import seaborn as sns
import torch
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, roc_curve

from ml_pipeline.config import KPIConfig, PipelineConfig
from ml_pipeline.train_xgboost import (
    assert_real_provenance,
    compute_classification_metrics,
    find_optimal_threshold,
)
from ml_pipeline.urlnet_model import URLNet
from shared.feature_extractor import URLFeatureExtractor
from shared.url_tokenizer import URLTokenizer

logger = logging.getLogger(__name__)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -50.0, 50.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def _load_urlnet_components(
    artifacts_dir: Path,
) -> tuple[URLTokenizer, URLNet, ort.InferenceSession | None, float]:
    vocab_path = artifacts_dir / "urlnet_vocab.json"
    config_path = artifacts_dir / "urlnet_config.json"
    pt_path = artifacts_dir / "urlnet.pt"
    threshold_path = artifacts_dir / "urlnet_threshold.json"
    onnx_path = artifacts_dir / "urlnet.onnx"

    tokenizer = URLTokenizer.load(vocab_path)
    net_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model = URLNet(
        char_vocab_size=int(net_cfg["char_vocab_size"]),
        word_vocab_size=int(net_cfg["word_vocab_size"]),
        char_embed_dim=int(net_cfg["char_embed_dim"]),
        word_embed_dim=int(net_cfg["word_embed_dim"]),
        num_filters=int(net_cfg["num_filters"]),
        char_kernel_sizes=net_cfg["char_kernel_sizes"],
        word_kernel_sizes=net_cfg["word_kernel_sizes"],
        hidden_dim=int(net_cfg["hidden_dim"]),
        dropout=float(net_cfg["dropout"]),
    )
    state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    ort_session: ort.InferenceSession | None = None
    if onnx_path.exists():
        ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    urlnet_thr = float(threshold_data["decision_threshold"])
    return tokenizer, model, ort_session, urlnet_thr


def _predict_urlnet_batch(
    urls: Sequence[str],
    tokenizer: URLTokenizer,
    model: URLNet,
    ort_session: ort.InferenceSession | None,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    char_mat, word_mat = tokenizer.encode_batch(urls)
    n_items = len(urls)
    probs_parts: list[np.ndarray] = []

    if ort_session is not None:
        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            logits = ort_session.run(
                ["logits"],
                {"char_ids": char_mat[start:end], "word_ids": word_mat[start:end]},
            )[0]
            probs_parts.append(_sigmoid(np.asarray(logits)))
    else:
        with torch.inference_mode():
            for start in range(0, n_items, batch_size):
                end = min(start + batch_size, n_items)
                logits_t = model(
                    torch.from_numpy(char_mat[start:end]),
                    torch.from_numpy(word_mat[start:end]),
                )
                probs_parts.append(torch.sigmoid(logits_t).numpy().astype(np.float64))

    return np.concatenate(probs_parts, axis=0) if probs_parts else np.empty(0, dtype=np.float64)


def _tune_ensemble_on_validation(
    y_val: np.ndarray,
    xgb_val_probs: np.ndarray,
    urlnet_val_probs: np.ndarray,
    kpi: KPIConfig,
) -> dict[str, Any]:
    """Grid-search ensemble weight alpha and decision threshold strictly on Validation Set."""
    best_record: dict[str, Any] | None = None
    tier_priority = {"all_kpis_met": 3, "recall_target_met": 2, "best_effort_fallback": 1}

    for alpha_raw in np.linspace(0.30, 0.70, 9):
        alpha = float(round(float(alpha_raw), 4))
        blended = alpha * xgb_val_probs + (1.0 - alpha) * urlnet_val_probs
        thr_res = find_optimal_threshold(
            y_val,
            blended,
            min_recall=kpi.min_recall,
            min_accuracy=kpi.min_accuracy,
            min_f1=kpi.min_f1,
        )
        val_m = thr_res["validation_metrics"]
        rank_tuple = (
            tier_priority[thr_res["tier_matched"]],
            float(val_m["f1_score"]),
            float(val_m["roc_auc"]),
            float(val_m["recall"]),
        )
        if best_record is None or rank_tuple > best_record["rank_tuple"]:
            best_record = {
                "alpha": alpha,
                "threshold": float(thr_res["threshold"]),
                "tier_matched": thr_res["tier_matched"],
                "validation_metrics": val_m,
                "rank_tuple": rank_tuple,
            }

    assert best_record is not None
    best_record.pop("rank_tuple", None)
    return best_record


def _check_kpi(metrics: dict[str, Any], kpi: KPIConfig) -> dict[str, bool]:
    acc_ok = float(metrics["accuracy"]) >= kpi.min_accuracy
    f1_ok = float(metrics["f1_score"]) >= kpi.min_f1
    rec_ok = float(metrics["recall"]) >= kpi.min_recall
    return {
        "accuracy_ge_95": acc_ok,
        "f1_ge_95": f1_ok,
        "recall_ge_94": rec_ok,
        "all_passed": acc_ok and f1_ok and rec_ok,
    }


def _benchmark_cpu_latency(
    urls: Sequence[str],
    extractor: URLFeatureExtractor,
    xgb_model: xgb.XGBClassifier,
    tokenizer: URLTokenizer,
    pt_model: URLNet,
    ort_session: ort.InferenceSession | None,
    alpha: float,
) -> dict[str, dict[str, float]]:
    """Measure single-URL end-to-end CPU inference latency (feature/token + model)."""
    sample_urls = list(urls[:200])
    if not sample_urls:
        return {}

    xgb_booster = xgb_model.get_booster()
    # Warm-up 2 iterations to eliminate first-call allocations
    for warm_url in sample_urls[:2]:
        vec = extractor.extract_vector(warm_url).reshape(1, -1)
        xgb_booster.inplace_predict(vec)
        c_ids, w_ids = tokenizer.encode_single(warm_url)
        with torch.inference_mode():
            pt_model(torch.from_numpy(c_ids).unsqueeze(0), torch.from_numpy(w_ids).unsqueeze(0))
        if ort_session is not None:
            ort_session.run(["logits"], {"char_ids": c_ids[None, :], "word_ids": w_ids[None, :]})

    xgb_times: list[float] = []
    pt_times: list[float] = []
    onnx_times: list[float] = []
    ens_times: list[float] = []

    for url in sample_urls:
        t0 = time.perf_counter()
        vec = extractor.extract_vector(url).reshape(1, -1)
        _ = float(xgb_booster.inplace_predict(vec)[0])
        t_xgb = (time.perf_counter() - t0) * 1000.0
        xgb_times.append(t_xgb)

        t1 = time.perf_counter()
        c_ids, w_ids = tokenizer.encode_single(url)
        with torch.inference_mode():
            logit_pt = pt_model(
                torch.from_numpy(c_ids).unsqueeze(0),
                torch.from_numpy(w_ids).unsqueeze(0),
            )
            _ = float(torch.sigmoid(logit_pt).item())
        t_pt = (time.perf_counter() - t1) * 1000.0
        pt_times.append(t_pt)

        if ort_session is not None:
            t2 = time.perf_counter()
            c_ids_o, w_ids_o = tokenizer.encode_single(url)
            logit_o = ort_session.run(
                ["logits"],
                {"char_ids": c_ids_o[None, :], "word_ids": w_ids_o[None, :]},
            )[0]
            _ = float(_sigmoid(np.asarray(logit_o))[0])
            t_onnx = (time.perf_counter() - t2) * 1000.0
            onnx_times.append(t_onnx)

        t3 = time.perf_counter()
        vec_e = extractor.extract_vector(url).reshape(1, -1)
        p_x = float(xgb_booster.inplace_predict(vec_e)[0])
        c_e, w_e = tokenizer.encode_single(url)
        if ort_session is not None:
            l_e = ort_session.run(
                ["logits"],
                {"char_ids": c_e[None, :], "word_ids": w_e[None, :]},
            )[0]
            p_u = float(_sigmoid(np.asarray(l_e))[0])
        else:
            with torch.inference_mode():
                l_pt = pt_model(
                    torch.from_numpy(c_e).unsqueeze(0),
                    torch.from_numpy(w_e).unsqueeze(0),
                )
                p_u = float(torch.sigmoid(l_pt).item())
        _ = alpha * p_x + (1.0 - alpha) * p_u
        ens_times.append((time.perf_counter() - t3) * 1000.0)

    def _summarize(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
        }

    summary: dict[str, dict[str, float]] = {
        "xgboost": _summarize(xgb_times),
        "urlnet_pytorch": _summarize(pt_times),
        "ensemble": _summarize(ens_times),
    }
    if onnx_times:
        summary["urlnet_onnx"] = _summarize(onnx_times)
    return summary


def _save_plots(
    *,
    results_dir: Path,
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    metrics_map: dict[str, dict[str, Any]],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, title) in zip(
        axes,
        [("xgboost", "XGBoost"), ("urlnet", "URLNet (CNN)"), ("ensemble", "Ensemble")],
        strict=True,
    ):
        cm = metrics_map[name]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Benign", "Pred Phishing"],
            yticklabels=["True Benign", "True Phishing"],
            ax=ax,
        )
        ax.set_title(
            f"{title}\nAcc={metrics_map[name]['accuracy'] * 100:.2f}% | "
            f"Rec={metrics_map[name]['recall'] * 100:.2f}%"
        )
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 2. ROC & Precision-Recall Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    for name, label in [("xgboost", "XGBoost"), ("urlnet", "URLNet"), ("ensemble", "Ensemble")]:
        probs = probs_map[name]
        if len(np.unique(y_test)) > 1:
            fpr, tpr, _ = roc_curve(y_test, probs)
            prec, rec, _ = precision_recall_curve(y_test, probs)
            auc_val = metrics_map[name]["roc_auc"]
            ax_roc.plot(fpr, tpr, label=f"{label} (AUC={auc_val:.4f})")
            ax_pr.plot(rec, prec, label=label)
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_title("ROC Curve (Test Set)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)

    ax_pr.set_title("Precision-Recall Curve (Test Set)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def _render_evaluation_markdown(
    *,
    report_path: Path,
    metrics_payload: dict[str, Any],
    top_10_features: Sequence[dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# Báo cáo Đánh giá Mô hình Phát hiện Phishing (Test Set)",
        "",
        f"- **Thời gian đánh giá (UTC):** `{metrics_payload['evaluated_at_utc']}`",
        f"- **Số mẫu Validation:** `{metrics_payload['dataset']['val_rows']:,}` | "
        f"**Số mẫu Test độc lập:** `{metrics_payload['dataset']['test_rows']:,}`",
        f"- **Ensemble Weight:** `alpha={metrics_payload['ensemble']['alpha']:.2f}` "
        f"(`{metrics_payload['ensemble']['alpha']:.2f} * XGBoost + "
        f"{1.0 - metrics_payload['ensemble']['alpha']:.2f} * URLNet`)",
        "",
        "## 1. Bảng Chỉ số Đánh giá trên Tập Test (5 Chỉ số Bắt buộc + KPI Gate)",
        "",
        "| Mô hình | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | KPI Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    model_entries = [
        ("xgboost", "XGBoost"),
        ("urlnet", "URLNet (1D-CNN)"),
        ("ensemble", "Ensemble"),
    ]
    for key, display in model_entries:
        m = metrics_payload["test_metrics"][key]
        kpi = metrics_payload["kpi_check"][key]
        status = "PASS" if kpi["all_passed"] else "FAIL"
        lines.append(
            f"| {display} | {m['decision_threshold']:.3f} | "
            f"{m['accuracy'] * 100:.2f}% | {m['precision'] * 100:.2f}% | "
            f"{m['recall'] * 100:.2f}% | {m['f1_score'] * 100:.2f}% | "
            f"{m['roc_auc']:.4f} | **{status}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Confusion Matrix trên Tập Test",
            "",
            "| Mô hình | TP | FP | TN | FN |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, display in [("xgboost", "XGBoost"), ("urlnet", "URLNet"), ("ensemble", "Ensemble")]:
        cm = metrics_payload["test_metrics"][key]["confusion_matrix"]
        lines.append(
            f"| {display} | {cm['tp']:,} | {cm['fp']:,} | {cm['tn']:,} | {cm['fn']:,} |"
        )

    lines.extend(
        [
            "",
            "## 3. Độ trễ Suy luận Đơn lẻ trên CPU (200 URL Test thực tế)",
            "",
            "| Thành phần | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) | < 100ms |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for name, lat in metrics_payload["latency_benchmark_ms"].items():
        ok = "PASS" if lat["p95_ms"] < 100.0 else "FAIL"
        lines.append(
            f"| `{name}` | {lat['mean_ms']:.2f} | {lat['p50_ms']:.2f} | "
            f"{lat['p95_ms']:.2f} | {lat['max_ms']:.2f} | **{ok}** |"
        )

    if top_10_features:
        lines.extend(
            [
                "",
                "## 4. Top 10 Đặc trưng Quan trọng Nhất (XGBoost Gain)",
                "",
                "| Hạng | Đặc trưng | Gain | Tỷ trọng chuẩn hóa |",
                "| :---: | :--- | ---: | ---: |",
            ]
        )
        for item in top_10_features:
            lines.append(
                f"| {item['rank']} | `{item['feature']}` | "
                f"{item['gain']:.2f} | {item['normalized_importance'] * 100:.2f}% |"
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(
    *,
    processed_dir: Path,
    artifacts_dir: Path,
    results_dir: Path,
    provenance_path: Path,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Tune Ensemble on Validation, evaluate all models on Test, and save ``metrics.json``."""
    assert_real_provenance(provenance_path, allow_synthetic=allow_synthetic)

    cfg = PipelineConfig()
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    y_val = val_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    # Load XGBoost
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(artifacts_dir / "xgboost_model.json")
    xgb_thr_data = json.loads(
        (artifacts_dir / "xgboost_threshold.json").read_text(encoding="utf-8")
    )
    xgb_threshold = float(xgb_thr_data["decision_threshold"])

    imp_path = artifacts_dir / "xgboost_feature_importance.json"
    top_10_features: list[dict[str, Any]] = []
    if imp_path.exists():
        top_10_features = json.loads(imp_path.read_text(encoding="utf-8")).get("top_10", [])

    # Load URLNet (PyTorch + optional ONNX)
    tokenizer, pt_model, ort_session, urlnet_threshold = _load_urlnet_components(artifacts_dir)

    extractor = URLFeatureExtractor()
    x_val = extractor.extract_batch(val_df["normalized_url"].tolist())
    x_test = extractor.extract_batch(test_df["normalized_url"].tolist())

    xgb_val_probs = np.asarray(xgb_model.predict_proba(x_val)[:, 1], dtype=np.float64)
    xgb_test_probs = np.asarray(xgb_model.predict_proba(x_test)[:, 1], dtype=np.float64)

    urlnet_val_probs = _predict_urlnet_batch(
        val_df["normalized_url"].tolist(), tokenizer, pt_model, ort_session
    )
    urlnet_test_probs = _predict_urlnet_batch(
        test_df["normalized_url"].tolist(), tokenizer, pt_model, ort_session
    )

    ensemble_val = _tune_ensemble_on_validation(
        y_val, xgb_val_probs, urlnet_val_probs, cfg.kpi
    )
    alpha = float(ensemble_val["alpha"])
    ens_threshold = float(ensemble_val["threshold"])
    ens_test_probs = alpha * xgb_test_probs + (1.0 - alpha) * urlnet_test_probs

    ensemble_cfg_path = artifacts_dir / "ensemble_config.json"
    ensemble_cfg_path.write_text(
        json.dumps(
            {
                "xgboost_weight": alpha,
                "urlnet_weight": float(round(1.0 - alpha, 4)),
                "decision_threshold": ens_threshold,
                "tier_matched": ensemble_val["tier_matched"],
                "validation_metrics": ensemble_val["validation_metrics"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    xgb_test_m = compute_classification_metrics(y_test, xgb_test_probs, xgb_threshold)
    xgb_test_m["decision_threshold"] = xgb_threshold
    urlnet_test_m = compute_classification_metrics(y_test, urlnet_test_probs, urlnet_threshold)
    urlnet_test_m["decision_threshold"] = urlnet_threshold
    ens_test_m = compute_classification_metrics(y_test, ens_test_probs, ens_threshold)
    ens_test_m["decision_threshold"] = ens_threshold

    test_metrics = {
        "xgboost": xgb_test_m,
        "urlnet": urlnet_test_m,
        "ensemble": ens_test_m,
    }
    kpi_check = {
        name: _check_kpi(metrics, cfg.kpi)
        for name, metrics in test_metrics.items()
    }

    latency_summary = _benchmark_cpu_latency(
        test_df["normalized_url"].tolist(),
        extractor,
        xgb_model,
        tokenizer,
        pt_model,
        ort_session,
        alpha,
    )

    metrics_payload: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "test_phishing": int(np.sum(y_test == 1)),
            "test_benign": int(np.sum(y_test == 0)),
        },
        "kpi_targets": {
            "min_accuracy": cfg.kpi.min_accuracy,
            "min_f1": cfg.kpi.min_f1,
            "min_recall": cfg.kpi.min_recall,
            "max_api_latency_ms": 100.0,
        },
        "ensemble": {
            "alpha": alpha,
            "urlnet_weight": float(round(1.0 - alpha, 4)),
            "decision_threshold": ens_threshold,
            "validation_metrics": ensemble_val["validation_metrics"],
        },
        "test_metrics": test_metrics,
        "kpi_check": kpi_check,
        "latency_benchmark_ms": latency_summary,
        "top_10_features": top_10_features,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _save_plots(
        results_dir=results_dir,
        y_test=y_test,
        probs_map={
            "xgboost": xgb_test_probs,
            "urlnet": urlnet_test_probs,
            "ensemble": ens_test_probs,
        },
        metrics_map=test_metrics,
    )
    _render_evaluation_markdown(
        report_path=results_dir / "evaluation_report.md",
        metrics_payload=metrics_payload,
        top_10_features=top_10_features,
    )

    for name in ("xgboost", "urlnet", "ensemble"):
        m = test_metrics[name]
        logger.info(
            "TEST %-8s | Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f AUC=%.4f | KPI=%s",
            name.upper(),
            m["accuracy"],
            m["precision"],
            m["recall"],
            m["f1_score"],
            m["roc_auc"],
            "PASS" if kpi_check[name]["all_passed"] else "FAIL",
        )
    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Test Set evaluation."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(description="Evaluate XGBoost, URLNet, and Ensemble.")
    parser.add_argument("--processed-dir", type=Path, default=defaults.processed_dir)
    parser.add_argument("--artifacts-dir", type=Path, default=defaults.artifacts_dir)
    parser.add_argument("--results-dir", type=Path, default=defaults.results_dir)
    parser.add_argument("--provenance-path", type=Path, default=defaults.provenance_path)
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow synthetic data strictly for automated unit/smoke tests.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Test Set evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    run_evaluation(
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        results_dir=args.results_dir,
        provenance_path=args.provenance_path,
        allow_synthetic=args.allow_synthetic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
