"""Unit tests for shared URL normalization, feature extraction, and tokenization."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from shared import (
    FEATURE_NAMES,
    InvalidURLError,
    ModelLoadError,
    URLFeatureExtractor,
    URLTokenizer,
    normalize_url,
)


def test_normalize_url_valid_cases() -> None:
    assert normalize_url("  HTTPS://Example.COM/Path?a=1 ") == "https://example.com/Path?a=1"
    assert normalize_url("google.com") == "http://google.com"
    assert normalize_url("example.com:8080/login") == "http://example.com:8080/login"
    assert normalize_url("http://192.168.1.10/auth") == "http://192.168.1.10/auth"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "not_a_domain",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "ftp://files.example.com/file.zip",
        "https://bad domain.com/login",
        "https://example.com/\x00test",
        "https://example.com/" + ("a" * 5000),
    ],
)
def test_normalize_url_rejects_invalid_inputs(bad_url: str) -> None:
    with pytest.raises(InvalidURLError):
        normalize_url(bad_url)


def test_feature_extractor_dimensions_and_signals() -> None:
    extractor = URLFeatureExtractor()
    names = extractor.get_feature_names()
    assert len(names) == 40
    assert tuple(names) == FEATURE_NAMES

    phish_url = "http://paypal-verify.xyz/login/confirm?session=998877"
    vec = extractor.extract_vector(phish_url)
    assert vec.shape == (40,)
    assert vec.dtype == np.float32

    features = extractor.extract_dict(phish_url)
    assert features["is_https"] == 0.0
    assert features["is_suspicious_tld"] == 1.0
    assert features["brand_impersonation_flag"] == 1.0
    assert features["suspicious_keyword_count"] >= 2.0
    assert features["url_entropy"] > 0.0

    benign_features = extractor.extract_dict("https://www.paypal.com/signin")
    assert benign_features["is_https"] == 1.0
    assert benign_features["brand_impersonation_flag"] == 0.0
    assert benign_features["is_suspicious_tld"] == 0.0

    ip_features = extractor.extract_dict("http://192.168.0.55:8080/admin")
    assert ip_features["has_ip_address"] == 1.0
    assert ip_features["has_non_standard_port"] == 1.0

    puny_features = extractor.extract_dict("https://xn--pple-43d.com/account")
    assert puny_features["is_punycode"] == 1.0

    short_features = extractor.extract_dict("https://bit.ly/3xYzAbc")
    assert short_features["is_url_shortener"] == 1.0

    signals = extractor.explain_signals(features)
    assert len(signals) >= 2


def test_feature_extractor_batch_consistency_and_speed() -> None:
    extractor = URLFeatureExtractor()
    urls = [
        "https://www.wikipedia.org/wiki/Python_(programming_language)",
        "http://secure-login.apple.com.verify-id.top/auth?token=abc123",
        "http://10.0.0.1/webscr",
        "https://docs.python.org/3/library/urllib.parse.html",
    ] * 50

    batch_df = extractor.extract_batch(urls[:4])
    assert list(batch_df.columns) == list(FEATURE_NAMES)
    for idx, url in enumerate(urls[:4]):
        np.testing.assert_allclose(
            extractor.extract_vector(url),
            batch_df.iloc[idx].to_numpy(dtype=np.float32),
        )

    start = time.perf_counter()
    for url in urls:
        extractor.extract_vector(url)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    avg_ms = elapsed_ms / len(urls)
    assert avg_ms < 5.0, f"Expected < 5ms/URL offline extraction, got {avg_ms:.3f}ms"


def test_url_tokenizer_fit_encode_and_roundtrip(tmp_path: Path) -> None:
    train_urls = [
        "https://example.com/docs/guide",
        "http://login-verify.xyz/account/update",
        "https://example.com/docs/reference",
    ]
    tokenizer = URLTokenizer(max_char_len=200, max_word_len=50, min_word_freq=1).fit(train_urls)
    assert tokenizer.char_vocab_size > 10
    assert tokenizer.word_vocab_size > 2

    char_ids, word_ids = tokenizer.encode_single(train_urls[0])
    assert char_ids.shape == (200,)
    assert word_ids.shape == (50,)
    assert char_ids.dtype == np.int64
    assert word_ids.dtype == np.int64

    batch_chars, batch_words = tokenizer.encode_batch(train_urls)
    assert batch_chars.shape == (3, 200)
    assert batch_words.shape == (3, 50)

    vocab_path = tmp_path / "urlnet_vocab.json"
    tokenizer.save(vocab_path)
    loaded = URLTokenizer.load(vocab_path)

    loaded_chars, loaded_words = loaded.encode_single(train_urls[0])
    np.testing.assert_array_equal(char_ids, loaded_chars)
    np.testing.assert_array_equal(word_ids, loaded_words)


def test_url_tokenizer_load_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        URLTokenizer.load(tmp_path / "does_not_exist.json")
