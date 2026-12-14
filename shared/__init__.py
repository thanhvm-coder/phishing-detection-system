"""Shared package providing unified feature extraction, URL tokenization, and exceptions."""

from __future__ import annotations

from shared.exceptions import (
    FeatureExtractionError,
    InvalidURLError,
    ModelInferenceError,
    ModelLoadError,
    PhishingDetectionError,
)
from shared.feature_extractor import (
    FEATURE_NAMES,
    MAX_URL_LENGTH,
    URLFeatureExtractor,
    extract_registrable_domain,
    normalize_url,
)
from shared.url_tokenizer import URLTokenizer

__all__ = [
    "FEATURE_NAMES",
    "MAX_URL_LENGTH",
    "URLFeatureExtractor",
    "URLTokenizer",
    "extract_registrable_domain",
    "normalize_url",
    "PhishingDetectionError",
    "InvalidURLError",
    "FeatureExtractionError",
    "ModelLoadError",
    "ModelInferenceError",
]
