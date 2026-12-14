"""Pure PyTorch 1D-CNN URLNet architecture and ONNX export helper.

Designed to be mathematically transparent and CPU-efficient:
1. Character-level branch embeds each character index ``(B, L_c) -> (B, L_c, D_c)``
   and applies parallel multi-scale 1D convolutions (n-gram motifs of widths 3..6).
2. Word-level branch embeds each delimiter-split token ``(B, L_w) -> (B, L_w, D_w)``
   and applies parallel 1D convolutions (phrase motifs of widths 3..5).
3. Global max pooling ``max_t ReLU(conv_k(x))`` captures the strongest motif
   response anywhere along the URL, followed by concatenation and a 2-layer MLP.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.exceptions import ModelInferenceError


class URLNet(nn.Module):
    """Dual-branch Character + Word 1D-CNN for raw URL phishing classification."""

    char_vocab_size: int
    word_vocab_size: int
    char_embed_dim: int
    word_embed_dim: int
    num_filters: int
    char_kernel_sizes: tuple[int, ...]
    word_kernel_sizes: tuple[int, ...]
    hidden_dim: int
    dropout_rate: float

    def __init__(
        self,
        *,
        char_vocab_size: int,
        word_vocab_size: int,
        char_embed_dim: int = 32,
        word_embed_dim: int = 32,
        num_filters: int = 64,
        char_kernel_sizes: Sequence[int] = (3, 4, 5, 6),
        word_kernel_sizes: Sequence[int] = (3, 4, 5),
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.char_vocab_size = int(char_vocab_size)
        self.word_vocab_size = int(word_vocab_size)
        self.char_embed_dim = int(char_embed_dim)
        self.word_embed_dim = int(word_embed_dim)
        self.num_filters = int(num_filters)
        self.char_kernel_sizes = tuple(int(k) for k in char_kernel_sizes)
        self.word_kernel_sizes = tuple(int(k) for k in word_kernel_sizes)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout)

        # Branch 1: Character-level embedding + multi-scale 1D convolutions
        self.char_embedding = nn.Embedding(
            num_embeddings=self.char_vocab_size,
            embedding_dim=self.char_embed_dim,
            padding_idx=0,
        )
        self.char_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=self.char_embed_dim,
                    out_channels=self.num_filters,
                    kernel_size=k,
                )
                for k in self.char_kernel_sizes
            ]
        )

        # Branch 2: Word-level embedding + multi-scale 1D convolutions
        self.word_embedding = nn.Embedding(
            num_embeddings=self.word_vocab_size,
            embedding_dim=self.word_embed_dim,
            padding_idx=0,
        )
        self.word_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=self.word_embed_dim,
                    out_channels=self.num_filters,
                    kernel_size=k,
                )
                for k in self.word_kernel_sizes
            ]
        )

        # Classification head combining pooled character and word feature maps
        concat_dim = self.num_filters * (
            len(self.char_kernel_sizes) + len(self.word_kernel_sizes)
        )
        self.dropout1 = nn.Dropout(p=self.dropout_rate)
        self.fc1 = nn.Linear(concat_dim, self.hidden_dim)
        self.dropout2 = nn.Dropout(p=self.dropout_rate * 0.7)
        self.fc2 = nn.Linear(self.hidden_dim, 1)

    def _encode_branch(
        self,
        token_ids: torch.Tensor,
        embedding: nn.Embedding,
        convs: nn.ModuleList,
    ) -> list[torch.Tensor]:
        # token_ids: (B, L) -> embedded: (B, L, D) -> transposed for Conv1d: (B, D, L)
        embedded = embedding(token_ids).transpose(1, 2)
        pooled_maps: list[torch.Tensor] = []
        for conv in convs:
            # conv_out: (B, C, L - k + 1) -> ReLU -> Global Max Pooling over time: (B, C)
            activated = F.relu(conv(embedded))
            pooled = torch.amax(activated, dim=2)
            pooled_maps.append(pooled)
        return pooled_maps

    def forward(self, char_ids: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
        """Compute raw phishing logit of shape ``(B,)`` from char & word token IDs."""
        char_features = self._encode_branch(char_ids, self.char_embedding, self.char_convs)
        word_features = self._encode_branch(word_ids, self.word_embedding, self.word_convs)

        combined = torch.cat([*char_features, *word_features], dim=1)
        hidden = F.relu(self.fc1(self.dropout1(combined)))
        logits = self.fc2(self.dropout2(hidden)).squeeze(1)
        return logits

    def export_config_dict(self) -> dict[str, Any]:
        """Serialize architecture hyperparameters so checkpoints reload cleanly."""
        return {
            "char_vocab_size": self.char_vocab_size,
            "word_vocab_size": self.word_vocab_size,
            "char_embed_dim": self.char_embed_dim,
            "word_embed_dim": self.word_embed_dim,
            "num_filters": self.num_filters,
            "char_kernel_sizes": list(self.char_kernel_sizes),
            "word_kernel_sizes": list(self.word_kernel_sizes),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout_rate,
        }


def export_urlnet_to_onnx(
    model: URLNet,
    output_path: Path,
    *,
    max_char_len: int = 200,
    max_word_len: int = 50,
) -> Path:
    """Export trained URLNet to ONNX and verify numerical parity via ONNXRuntime."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.eval().cpu()

    dummy_chars = torch.zeros((1, max_char_len), dtype=torch.long)
    dummy_words = torch.zeros((1, max_word_len), dtype=torch.long)

    torch.onnx.export(
        cpu_model,
        (dummy_chars, dummy_words),
        str(output_path),
        dynamo=False,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["char_ids", "word_ids"],
        output_names=["logits"],
        dynamic_axes={
            "char_ids": {0: "batch_size"},
            "word_ids": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    # Verify numerical parity between PyTorch and ONNXRuntime on a batch of 4 samples
    rng = np.random.default_rng(42)
    test_chars = rng.integers(
        0, max(cpu_model.char_vocab_size, 2), size=(4, max_char_len), dtype=np.int64
    )
    test_words = rng.integers(
        0, max(cpu_model.word_vocab_size, 2), size=(4, max_word_len), dtype=np.int64
    )

    with torch.inference_mode():
        pt_logits = cpu_model(
            torch.from_numpy(test_chars),
            torch.from_numpy(test_words),
        ).numpy()

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(
        ["logits"],
        {"char_ids": test_chars, "word_ids": test_words},
    )[0]

    max_diff = float(np.max(np.abs(pt_logits - np.asarray(ort_logits))))
    if max_diff > 1e-4:
        raise ModelInferenceError(
            f"ONNX export parity check failed: max_abs_diff={max_diff:.6f} > 1e-4."
        )
    return output_path
