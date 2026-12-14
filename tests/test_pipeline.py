"""Integration & unit tests for data provenance, preprocessing, and Phase 2 models."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from ml_pipeline.download_data import build_sample_dataset
from ml_pipeline.preprocess import run_preprocessing
from ml_pipeline.train_xgboost import compute_classification_metrics, find_optimal_threshold
from ml_pipeline.urlnet_model import URLNet, export_urlnet_to_onnx


def test_offline_sample_download_and_leak_free_preprocess(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    provenance_path = tmp_path / "data_provenance.json"
    summary_path = tmp_path / "dataset_summary.md"

    sample_csv = build_sample_dataset(
        raw_dir,
        sample_size=240,
        offline_sample=True,
        seed=42,
        provenance_path=provenance_path,
    )
    assert sample_csv.exists()
    raw_df = pd.read_csv(sample_csv)
    assert len(raw_df) == 240
    assert set(raw_df["label"].unique()) == {0, 1}

    stats = run_preprocessing(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        use_sample=True,
        enrich_benign_paths=True,
        seed=42,
        provenance_path=provenance_path,
        summary_path=summary_path,
    )
    assert stats["domain_leakage_free"] is True

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    assert len(train_df) + len(val_df) + len(test_df) == stats["total_clean_records"]
    assert set(train_df["label"].unique()) == {0, 1}
    assert set(val_df["label"].unique()) == {0, 1}
    assert set(test_df["label"].unique()) == {0, 1}

    train_domains = set(train_df["registrable_domain"])
    val_domains = set(val_df["registrable_domain"])
    test_domains = set(test_df["registrable_domain"])

    assert (train_domains & val_domains) == set()
    assert (train_domains & test_domains) == set()
    assert (val_domains & test_domains) == set()

    assert provenance_path.exists()
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["contains_synthetic_data"] is True
    assert provenance["totals"]["clean_count"] == stats["total_clean_records"]
    for src in provenance["sources"]:
        for required_key in (
            "source_url",
            "downloaded_at_utc",
            "raw_count",
            "dropped_invalid_count",
            "dropped_duplicate_count",
            "dropped_conflicting_count",
            "clean_count",
        ):
            assert required_key in src

    assert summary_path.exists()
    assert "data_provenance.json" in summary_path.read_text(encoding="utf-8")


def test_benign_bare_domain_path_enrichment(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    provenance_path = tmp_path / "data_provenance.json"
    summary_path = tmp_path / "dataset_summary.md"
    raw_dir.mkdir(parents=True, exist_ok=True)

    tranco_path = raw_dir / "tranco_top1m.csv"
    with tranco_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "domain"])
        for idx in range(60):
            writer.writerow([idx + 1, f"clean-site-{idx}.org"])

    openphish_path = raw_dir / "openphish.txt"
    phish_lines = [
        f"http://verify-login-{idx}.xyz/auth/confirm?id={idx}" for idx in range(60)
    ]
    openphish_path.write_text("\n".join(phish_lines) + "\n", encoding="utf-8")

    stats = run_preprocessing(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        use_sample=False,
        enrich_benign_paths=True,
        seed=42,
        provenance_path=provenance_path,
        summary_path=summary_path,
    )
    bias_info = stats["path_bias_mitigation"]
    assert bias_info["applied"] == 1.0
    assert bias_info["benign_has_path_before"] == 0.0
    assert bias_info["benign_has_path_after"] > 0.3

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    benign_urls = train_df[train_df["label"] == 0]["normalized_url"].tolist()
    assert any(urlsplit(u).path not in ("", "/") for u in benign_urls)


def test_metrics_and_threshold_search() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.05, 0.10, 0.15, 0.25, 0.45, 0.70, 0.85, 0.95], dtype=np.float64)

    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.40)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == {"tp": 4, "fp": 0, "tn": 4, "fn": 0}

    thr_res = find_optimal_threshold(
        y_true, y_prob, min_recall=0.94, min_accuracy=0.95, min_f1=0.95
    )
    assert thr_res["tier_matched"] == "all_kpis_met"
    assert 0.25 < thr_res["threshold"] <= 0.45


def test_urlnet_forward_and_onnx_export(tmp_path: Path) -> None:
    model = URLNet(
        char_vocab_size=96,
        word_vocab_size=500,
        char_embed_dim=16,
        word_embed_dim=16,
        num_filters=16,
        char_kernel_sizes=(3, 4),
        word_kernel_sizes=(3, 4),
        hidden_dim=32,
        dropout=0.2,
    ).eval()

    chars = torch.randint(0, 96, (3, 200), dtype=torch.long)
    words = torch.randint(0, 500, (3, 50), dtype=torch.long)
    with torch.inference_mode():
        logits = model(chars, words)
    assert logits.shape == (3,)

    onnx_path = export_urlnet_to_onnx(
        model,
        tmp_path / "urlnet.onnx",
        max_char_len=200,
        max_word_len=50,
    )
    assert onnx_path.exists()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(
        ["logits"],
        {"char_ids": chars.numpy(), "word_ids": words.numpy()},
    )[0]
    np.testing.assert_allclose(logits.numpy(), np.asarray(ort_logits), atol=1e-4)


def test_colab_notebook_is_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "ml_pipeline" / "train_urlnet_colab.ipynb"
    assert nb_path.exists()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    assert len(nb_data["cells"]) >= 5
