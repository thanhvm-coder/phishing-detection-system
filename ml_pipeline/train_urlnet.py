"""From-scratch PyTorch training script for URLNet (1D-CNN) with ONNX export.

Fits ``shared.url_tokenizer.URLTokenizer`` strictly on the Training set, trains
``URLNet`` with explicit BCEWithLogitsLoss + AdamW + gradient clipping + early
stopping, tunes the decision threshold on Validation probabilities, and exports
both ``urlnet.pt`` and ``urlnet.onnx``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml_pipeline.config import PipelineConfig
from ml_pipeline.train_xgboost import (
    assert_real_provenance,
    compute_classification_metrics,
    find_optimal_threshold,
)
from ml_pipeline.urlnet_model import URLNet, export_urlnet_to_onnx
from shared.url_tokenizer import URLTokenizer

logger = logging.getLogger(__name__)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but no CUDA GPU is available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_probabilities(
    model: URLNet,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Run inference_mode forward pass across a DataLoader and compute mean BCE loss."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs_parts: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        for char_batch, word_batch, label_batch in loader:
            char_batch = char_batch.to(device)
            word_batch = word_batch.to(device)
            label_batch = label_batch.to(device)

            logits = model(char_batch, word_batch)
            loss = criterion(logits, label_batch)
            batch_size = int(label_batch.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs_parts.append(probs)

    all_probs = (
        np.concatenate(probs_parts, axis=0)
        if probs_parts
        else np.empty(0, dtype=np.float32)
    )
    mean_loss = total_loss / max(total_samples, 1)
    return all_probs, mean_loss


def train_urlnet_model(
    *,
    processed_dir: Path,
    artifacts_dir: Path,
    provenance_path: Path,
    device_arg: str = "auto",
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    export_onnx: bool = True,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Train URLNet on tokenized URLs, save PyTorch & ONNX artifacts, and tune threshold."""
    assert_real_provenance(provenance_path, allow_synthetic=allow_synthetic)

    cfg = PipelineConfig()
    net_cfg = cfg.urlnet
    _set_reproducible_seed(net_cfg.random_seed)
    device = _resolve_device(device_arg)
    num_epochs = epochs if epochs is not None else net_cfg.epochs
    eff_batch_size = batch_size if batch_size is not None else net_cfg.batch_size
    eff_lr = learning_rate if learning_rate is not None else net_cfg.learning_rate

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Processed train/val parquet files not found in '{processed_dir}'."
        )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    tokenizer = URLTokenizer(
        max_char_len=net_cfg.max_char_len,
        max_word_len=net_cfg.max_word_len,
        max_word_vocab=net_cfg.max_word_vocab,
        min_word_freq=net_cfg.min_word_freq,
    ).fit(train_df["normalized_url"].tolist())

    logger.info(
        "Fitted URLTokenizer: char_vocab=%d, word_vocab=%d",
        tokenizer.char_vocab_size,
        tokenizer.word_vocab_size,
    )

    train_chars, train_words = tokenizer.encode_batch(train_df["normalized_url"].tolist())
    val_chars, val_words = tokenizer.encode_batch(val_df["normalized_url"].tolist())

    y_train_np = train_df["label"].to_numpy(dtype=np.float32)
    y_val_np = val_df["label"].to_numpy(dtype=np.float32)

    train_dataset = TensorDataset(
        torch.from_numpy(train_chars),
        torch.from_numpy(train_words),
        torch.from_numpy(y_train_np),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(val_chars),
        torch.from_numpy(val_words),
        torch.from_numpy(y_val_np),
    )

    train_generator = torch.Generator().manual_seed(net_cfg.random_seed)
    train_loader: DataLoader[tuple[torch.Tensor, ...]] = DataLoader(
        train_dataset,
        batch_size=eff_batch_size,
        shuffle=True,
        generator=train_generator,
    )
    val_loader: DataLoader[tuple[torch.Tensor, ...]] = DataLoader(
        val_dataset,
        batch_size=eff_batch_size * 2,
        shuffle=False,
    )

    model = URLNet(
        char_vocab_size=tokenizer.char_vocab_size,
        word_vocab_size=tokenizer.word_vocab_size,
        char_embed_dim=net_cfg.char_embed_dim,
        word_embed_dim=net_cfg.word_embed_dim,
        num_filters=net_cfg.num_filters,
        char_kernel_sizes=net_cfg.char_kernel_sizes,
        word_kernel_sizes=net_cfg.word_kernel_sizes,
        hidden_dim=net_cfg.hidden_dim,
        dropout=net_cfg.dropout,
    ).to(device)

    n_neg = float(np.sum(y_train_np == 0.0))
    n_pos = float(np.sum(y_train_np == 1.0))
    pos_weight_val = max(n_neg / max(n_pos, 1.0), 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=eff_lr,
        weight_decay=net_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    pt_path = artifacts_dir / "urlnet.pt"

    best_score = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, float]] = []

    logger.info(
        "Training URLNet on device=%s for up to %d epochs (train=%d, val=%d)...",
        device,
        num_epochs,
        len(train_df),
        len(val_df),
    )

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for char_batch, word_batch, label_batch in train_loader:
            char_batch = char_batch.to(device)
            word_batch = word_batch.to(device)
            label_batch = label_batch.to(device)

            # Mild word-token <UNK> dropout (p=0.10) prevents overfitting on unseen benign slugs
            unk_mask = (word_batch > 0) & (torch.rand(word_batch.shape, device=device) < 0.10)
            word_batch = word_batch.masked_fill(unk_mask, 1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(char_batch, word_batch)
            loss = criterion(logits, label_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = int(label_batch.shape[0])
            running_loss += float(loss.item()) * bs
            seen_samples += bs

        train_loss = running_loss / max(seen_samples, 1)
        val_probs, val_loss = _predict_probabilities(model, val_loader, device)
        val_metrics = compute_classification_metrics(
            y_val_np.astype(np.int64), val_probs, threshold=0.5
        )
        scheduler.step(val_metrics["f1_score"])

        epoch_record = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_recall": float(val_metrics["recall"]),
            "val_f1": float(val_metrics["f1_score"]),
            "val_roc_auc": float(val_metrics["roc_auc"]),
        }
        history.append(epoch_record)
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f | "
            "Acc=%.4f Rec=%.4f F1=%.4f AUC=%.4f",
            epoch,
            num_epochs,
            train_loss,
            val_loss,
            val_metrics["accuracy"],
            val_metrics["recall"],
            val_metrics["f1_score"],
            val_metrics["roc_auc"],
        )

        # Combine F1 and ROC-AUC slightly for deterministic tie-breaking
        monitor_score = float(val_metrics["f1_score"]) + 0.01 * float(val_metrics["roc_auc"])
        if monitor_score > best_score:
            best_score = monitor_score
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), pt_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= net_cfg.early_stopping_patience:
                logger.info("Early stopping triggered at epoch %d (best=%d).", epoch, best_epoch)
                break

    # Reload best weights for threshold tuning & ONNX export
    best_state = torch.load(pt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    best_val_probs, _ = _predict_probabilities(model, val_loader, device)

    threshold_result = find_optimal_threshold(
        y_val_np.astype(np.int64),
        best_val_probs,
        min_recall=cfg.kpi.min_recall,
        min_accuracy=cfg.kpi.min_accuracy,
        min_f1=cfg.kpi.min_f1,
    )

    vocab_path = artifacts_dir / "urlnet_vocab.json"
    tokenizer.save(vocab_path)

    config_path = artifacts_dir / "urlnet_config.json"
    config_path.write_text(
        json.dumps(model.export_config_dict(), indent=2),
        encoding="utf-8",
    )

    onnx_path: Path | None = None
    if export_onnx:
        onnx_path = export_urlnet_to_onnx(
            model,
            artifacts_dir / "urlnet.onnx",
            max_char_len=net_cfg.max_char_len,
            max_word_len=net_cfg.max_word_len,
        )
        logger.info("Exported and verified ONNX model at %s", onnx_path)

    threshold_payload: dict[str, Any] = {
        "model": "urlnet",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "best_epoch": best_epoch,
        "decision_threshold": threshold_result["threshold"],
        "tier_matched": threshold_result["tier_matched"],
        "validation_metrics": threshold_result["validation_metrics"],
        "training_history": history,
    }
    threshold_path = artifacts_dir / "urlnet_threshold.json"
    threshold_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    val_m = threshold_result["validation_metrics"]
    logger.info(
        "URLNet Best (epoch %d) Val @ thr=%.3f: Acc=%.4f, Prec=%.4f, Rec=%.4f, F1=%.4f, AUC=%.4f",
        best_epoch,
        threshold_result["threshold"],
        val_m["accuracy"],
        val_m["precision"],
        val_m["recall"],
        val_m["f1_score"],
        val_m["roc_auc"],
    )
    return {
        "pt_path": str(pt_path),
        "onnx_path": str(onnx_path) if onnx_path is not None else None,
        "vocab_path": str(vocab_path),
        "config_path": str(config_path),
        "threshold_path": str(threshold_path),
        "best_epoch": best_epoch,
        "threshold": threshold_result["threshold"],
        "validation_metrics": val_m,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for URLNet training."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(description="Train PyTorch URLNet 1D-CNN classifier.")
    parser.add_argument("--processed-dir", type=Path, default=defaults.processed_dir)
    parser.add_argument("--artifacts-dir", type=Path, default=defaults.artifacts_dir)
    parser.add_argument("--provenance-path", type=Path, default=defaults.provenance_path)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip ONNX export after PyTorch training.",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow synthetic data strictly for automated unit/smoke tests.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for URLNet training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    train_urlnet_model(
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        provenance_path=args.provenance_path,
        device_arg=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        export_onnx=not args.no_onnx,
        allow_synthetic=args.allow_synthetic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
