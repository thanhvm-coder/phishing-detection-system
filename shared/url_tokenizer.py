"""Shared character-level and word-level URL tokenizer for URLNet (CNN).

Ensuring both training and serving tokenize normalized URLs identically prevents
train/serve skew between ``ml_pipeline`` and ``backend``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from shared.exceptions import ModelLoadError
from shared.feature_extractor import normalize_url

PAD_TOKEN: str = "<PAD>"
UNK_TOKEN: str = "<UNK>"
_WORD_SPLIT_RE = re.compile(r"[/.\-_?=&:%+#~@;,:\[\]]+")


def _build_default_char_vocab() -> dict[str, int]:
    """Create deterministic printable ASCII character vocabulary."""
    vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for code_point in range(33, 127):
        ch = chr(code_point)
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


class URLTokenizer:
    """Deterministic character and word tokenizer for normalized URLs."""

    max_char_len: int
    max_word_len: int
    max_word_vocab: int
    min_word_freq: int
    char_vocab: dict[str, int]
    word_vocab: dict[str, int]

    def __init__(
        self,
        *,
        max_char_len: int = 200,
        max_word_len: int = 50,
        max_word_vocab: int = 20000,
        min_word_freq: int = 2,
        char_vocab: dict[str, int] | None = None,
        word_vocab: dict[str, int] | None = None,
    ) -> None:
        self.max_char_len = max_char_len
        self.max_word_len = max_word_len
        self.max_word_vocab = max_word_vocab
        self.min_word_freq = min_word_freq
        self.char_vocab = (
            dict(char_vocab) if char_vocab is not None else _build_default_char_vocab()
        )
        self.word_vocab = (
            dict(word_vocab)
            if word_vocab is not None
            else {PAD_TOKEN: 0, UNK_TOKEN: 1}
        )

    @property
    def char_vocab_size(self) -> int:
        """Total number of tokens in the character vocabulary."""
        return len(self.char_vocab)

    @property
    def word_vocab_size(self) -> int:
        """Total number of tokens in the word vocabulary."""
        return len(self.word_vocab)

    @staticmethod
    def _split_words(normalized_url: str) -> list[str]:
        return [tok for tok in _WORD_SPLIT_RE.split(normalized_url.lower()) if tok]

    def fit(self, urls: Sequence[str]) -> URLTokenizer:
        """Build the word vocabulary from training URLs only (avoiding leakage)."""
        counter: Counter[str] = Counter()
        for raw_url in urls:
            normalized = normalize_url(raw_url)
            counter.update(self._split_words(normalized))

        vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        capacity = max(self.max_word_vocab - 2, 0)
        # Sort by frequency descending, then lexicographically for full determinism
        sorted_tokens = sorted(
            (item for item in counter.items() if item[1] >= self.min_word_freq),
            key=lambda item: (-item[1], item[0]),
        )
        for token, _ in sorted_tokens[:capacity]:
            vocab[token] = len(vocab)

        self.word_vocab = vocab
        return self

    def encode_single(self, url: str) -> tuple[np.ndarray, np.ndarray]:
        """Encode a single URL into fixed-length ``(char_ids, word_ids)`` int64 arrays."""
        normalized = normalize_url(url)
        unk_char = self.char_vocab[UNK_TOKEN]
        unk_word = self.word_vocab[UNK_TOKEN]

        char_ids = np.zeros(self.max_char_len, dtype=np.int64)
        for idx, ch in enumerate(normalized[: self.max_char_len]):
            char_ids[idx] = self.char_vocab.get(ch, unk_char)

        word_ids = np.zeros(self.max_word_len, dtype=np.int64)
        words = self._split_words(normalized)
        for idx, word in enumerate(words[: self.max_word_len]):
            word_ids[idx] = self.word_vocab.get(word, unk_word)

        return char_ids, word_ids

    def encode_batch(self, urls: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Encode a batch of URLs into 2D ``(char_matrix, word_matrix)`` int64 arrays."""
        n_items = len(urls)
        char_matrix = np.zeros((n_items, self.max_char_len), dtype=np.int64)
        word_matrix = np.zeros((n_items, self.max_word_len), dtype=np.int64)
        for row_idx, url in enumerate(urls):
            char_ids, word_ids = self.encode_single(url)
            char_matrix[row_idx] = char_ids
            word_matrix[row_idx] = word_ids
        return char_matrix, word_matrix

    def save(self, path: Path) -> None:
        """Persist tokenizer hyperparameters and vocabularies as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "max_char_len": self.max_char_len,
            "max_word_len": self.max_word_len,
            "max_word_vocab": self.max_word_vocab,
            "min_word_freq": self.min_word_freq,
            "char_vocab": self.char_vocab,
            "word_vocab": self.word_vocab,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> URLTokenizer:
        """Load tokenizer configuration and vocabularies from JSON."""
        if not path.exists():
            raise ModelLoadError(f"Tokenizer vocabulary file not found: '{path}'.")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                max_char_len=int(data["max_char_len"]),
                max_word_len=int(data["max_word_len"]),
                max_word_vocab=int(data["max_word_vocab"]),
                min_word_freq=int(data["min_word_freq"]),
                char_vocab={str(k): int(v) for k, v in data["char_vocab"].items()},
                word_vocab={str(k): int(v) for k, v in data["word_vocab"].items()},
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ModelLoadError(f"Failed to load tokenizer from '{path}': {exc}") from exc
