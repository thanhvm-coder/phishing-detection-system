"""Centralized configuration dataclasses for the ML pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class KPIConfig:
    """Minimum required evaluation metrics on the held-out test set."""

    min_accuracy: float = 0.95
    min_f1: float = 0.95
    min_recall: float = 0.94


@dataclass(frozen=True)
class SplitConfig:
    """Deterministic grouped stratified dataset split settings."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42


@dataclass(frozen=True)
class XGBoostConfig:
    """Hyperparameters for tabular URL feature classification with XGBoost."""

    n_estimators: int = 600
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 2
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 30
    random_state: int = 42
    n_jobs: int = -1


@dataclass(frozen=True)
class URLNetConfig:
    """Lightweight CPU-friendly hyperparameters for PyTorch URLNet and ONNX export."""

    char_embed_dim: int = 32
    word_embed_dim: int = 32
    num_filters: int = 64
    char_kernel_sizes: tuple[int, ...] = (3, 4, 5, 6)
    word_kernel_sizes: tuple[int, ...] = (3, 4, 5)
    hidden_dim: int = 128
    dropout: float = 0.3
    max_char_len: int = 200
    max_word_len: int = 50
    max_word_vocab: int = 20000
    min_word_freq: int = 2
    batch_size: int = 256
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    export_onnx: bool = True
    random_seed: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level paths and configurations for training and evaluating models."""

    project_root: Path = field(default_factory=_default_project_root)
    kpi: KPIConfig = field(default_factory=KPIConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    urlnet: URLNetConfig = field(default_factory=URLNetConfig)

    @property
    def raw_dir(self) -> Path:
        """Directory containing raw downloaded datasets."""
        return self.project_root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        """Directory containing cleaned and grouped-split Parquet datasets."""
        return self.project_root / "data" / "processed"

    @property
    def provenance_path(self) -> Path:
        """JSON file recording exact data source URLs, timestamps, and cleaning counts."""
        return self.project_root / "data" / "data_provenance.json"

    @property
    def dataset_summary_path(self) -> Path:
        """Auto-generated markdown summary of provenance and processed splits."""
        return self.project_root / "data" / "dataset_summary.md"

    @property
    def artifacts_dir(self) -> Path:
        """Directory storing trained model weights, tokenizers, and ensemble config."""
        return self.project_root / "ml_pipeline" / "artifacts"

    @property
    def results_dir(self) -> Path:
        """Directory storing evaluation metrics JSON, reports, and plots."""
        return self.project_root / "ml_pipeline" / "results"
