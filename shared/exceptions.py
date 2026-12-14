"""Custom exception hierarchy shared across the ML pipeline and Flask backend."""

from __future__ import annotations


class PhishingDetectionError(Exception):
    """Base exception for all phishing detection system errors."""

    code: str
    details: dict[str, str] | None

    def __init__(
        self,
        message: str,
        *,
        code: str = "PHISHING_DETECTION_ERROR",
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


class InvalidURLError(PhishingDetectionError):
    """Raised when an input URL is empty, malformed, or uses an unsupported scheme."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_URL",
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class FeatureExtractionError(PhishingDetectionError):
    """Raised when deterministic URL feature extraction fails unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "FEATURE_EXTRACTION_ERROR",
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class ModelLoadError(PhishingDetectionError):
    """Raised when a required model artifact or vocabulary cannot be loaded."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "MODEL_LOAD_ERROR",
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class ModelInferenceError(PhishingDetectionError):
    """Raised when model execution fails during prediction."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "MODEL_INFERENCE_ERROR",
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)
