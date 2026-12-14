"""Lean, high-performance Flask REST API for real-time phishing detection (< 200ms).

Features:
- Startup preloading of XGBoost, ONNX/PyTorch URLNet, tokenizer, and ensemble config.
- Selectable ``MODEL_MODE`` (``ensemble`` | ``xgboost`` | ``urlnet``) & ``USE_ONNX`` via ``.env``.
- Thread-safe in-memory ``TTLCache`` for sub-millisecond repeat URL checks.
- Explainable ``reasons`` list derived from ``shared.feature_extractor.URLFeatureExtractor``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import xgboost as xgb
from cachetools import TTLCache
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from waitress import serve

from ml_pipeline.urlnet_model import URLNet
from shared import (
    FEATURE_NAMES,
    FeatureExtractionError,
    InvalidURLError,
    ModelInferenceError,
    ModelLoadError,
    URLFeatureExtractor,
    URLTokenizer,
    normalize_url,
)

logger = logging.getLogger(__name__)

VALID_MODEL_MODES: frozenset[str] = frozenset({"ensemble", "xgboost", "urlnet"})


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _parse_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BackendConfig:
    """Configuration for the Flask REST API loaded from environment variables."""

    host: str = "127.0.0.1"
    port: int = 5000
    threads: int = 4
    model_mode: str = "ensemble"
    use_onnx: bool = True
    artifacts_dir: Path = _default_project_root() / "ml_pipeline" / "artifacts"
    cache_maxsize: int = 10000
    cache_ttl_seconds: int = 300
    max_batch_size: int = 50
    cors_origins: tuple[str, ...] = (
        "chrome-extension://*",
        "http://127.0.0.1:*",
        "http://localhost:*",
    )

    @classmethod
    def from_env(cls) -> BackendConfig:
        """Load configuration from ``.env`` (if present) and process environment."""
        project_root = _default_project_root()
        load_dotenv(project_root / ".env", override=False)

        mode = os.getenv("MODEL_MODE", "ensemble").strip().lower()
        if mode not in VALID_MODEL_MODES:
            raise ValueError(
                f"Invalid MODEL_MODE '{mode}'. Expected one of {sorted(VALID_MODEL_MODES)}."
            )

        raw_artifacts = os.getenv("ARTIFACTS_DIR", "ml_pipeline/artifacts").strip()
        artifacts_path = Path(raw_artifacts)
        if not artifacts_path.is_absolute():
            artifacts_path = project_root / artifacts_path

        raw_origins = os.getenv("CORS_ORIGINS", "")
        cors_origins = (
            tuple(o.strip() for o in raw_origins.split(",") if o.strip())
            if raw_origins.strip()
            else cls.cors_origins
        )

        return cls(
            host=os.getenv("FLASK_HOST", "127.0.0.1").strip(),
            port=int(os.getenv("FLASK_PORT", "5000")),
            threads=int(os.getenv("FLASK_THREADS", "4")),
            model_mode=mode,
            use_onnx=_parse_bool(os.getenv("USE_ONNX"), default=True),
            artifacts_dir=artifacts_path,
            cache_maxsize=int(os.getenv("CACHE_MAXSIZE", "10000")),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "300")),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "50")),
            cors_origins=cors_origins,
        )


class PhishingModelService:
    """Thread-safe inference service preloading models once at server startup."""

    config: BackendConfig
    extractor: URLFeatureExtractor
    _xgb_booster: xgb.Booster | None
    _xgb_threshold: float
    _tokenizer: URLTokenizer | None
    _pt_model: URLNet | None
    _ort_session: ort.InferenceSession | None
    _urlnet_threshold: float
    _xgb_weight: float
    _urlnet_weight: float
    _ensemble_threshold: float
    _cache: TTLCache[str, dict[str, Any]]
    _cache_lock: threading.Lock

    def __init__(self, config: BackendConfig) -> None:
        if config.model_mode not in VALID_MODEL_MODES:
            raise ModelLoadError(
                f"Unsupported model_mode '{config.model_mode}'.",
                code="MODEL_LOAD_ERROR",
            )
        self.config = config
        self.extractor = URLFeatureExtractor()
        self._xgb_booster = None
        self._xgb_threshold = 0.5
        self._tokenizer = None
        self._pt_model = None
        self._ort_session = None
        self._urlnet_threshold = 0.5
        self._xgb_weight = 0.5
        self._urlnet_weight = 0.5
        self._ensemble_threshold = 0.5
        self._cache = TTLCache(
            maxsize=config.cache_maxsize,
            ttl=config.cache_ttl_seconds,
        )
        self._cache_lock = threading.Lock()

        self._load_artifacts()
        self._warmup()

    def _load_json(self, path: Path, *, required: bool = True) -> dict[str, Any] | None:
        if not path.exists():
            if required:
                raise ModelLoadError(f"Required model artifact missing: '{path}'.")
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ModelLoadError(f"Invalid JSON structure in '{path}'.")
            return data
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelLoadError(f"Failed to read artifact '{path}': {exc}") from exc

    def _load_artifacts(self) -> None:
        artifacts = self.config.artifacts_dir
        mode = self.config.model_mode

        ens_data = self._load_json(artifacts / "ensemble_config.json", required=False)
        if ens_data is not None:
            self._xgb_weight = float(ens_data.get("xgboost_weight", 0.5))
            self._urlnet_weight = float(ens_data.get("urlnet_weight", 0.5))
            self._ensemble_threshold = float(ens_data.get("decision_threshold", 0.5))

        if mode in {"xgboost", "ensemble"}:
            xgb_path = artifacts / "xgboost_model.json"
            if not xgb_path.exists():
                raise ModelLoadError(f"XGBoost model not found at '{xgb_path}'.")
            try:
                model = xgb.XGBClassifier()
                model.load_model(xgb_path)
                booster = model.get_booster()
                booster.set_param({"nthread": 1})
                self._xgb_booster = booster
            except (OSError, ValueError, RuntimeError) as exc:
                raise ModelLoadError(f"Failed to load XGBoost model: {exc}") from exc

            xgb_thr = self._load_json(artifacts / "xgboost_threshold.json", required=False)
            if xgb_thr is not None:
                self._xgb_threshold = float(xgb_thr.get("decision_threshold", 0.5))

        if mode in {"urlnet", "ensemble"}:
            self._tokenizer = URLTokenizer.load(artifacts / "urlnet_vocab.json")
            urlnet_thr = self._load_json(artifacts / "urlnet_threshold.json", required=False)
            if urlnet_thr is not None:
                self._urlnet_threshold = float(urlnet_thr.get("decision_threshold", 0.5))

            onnx_path = artifacts / "urlnet.onnx"
            if self.config.use_onnx and onnx_path.exists():
                try:
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 1
                    opts.inter_op_num_threads = 1
                    self._ort_session = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ModelLoadError(
                        f"Failed to initialize ONNXRuntime session: {exc}"
                    ) from exc
            else:
                cfg_data = self._load_json(artifacts / "urlnet_config.json", required=True)
                assert cfg_data is not None
                pt_path = artifacts / "urlnet.pt"
                if not pt_path.exists():
                    raise ModelLoadError(f"PyTorch URLNet weights not found at '{pt_path}'.")
                try:
                    net = URLNet(
                        char_vocab_size=int(cfg_data["char_vocab_size"]),
                        word_vocab_size=int(cfg_data["word_vocab_size"]),
                        char_embed_dim=int(cfg_data["char_embed_dim"]),
                        word_embed_dim=int(cfg_data["word_embed_dim"]),
                        num_filters=int(cfg_data["num_filters"]),
                        char_kernel_sizes=cfg_data["char_kernel_sizes"],
                        word_kernel_sizes=cfg_data["word_kernel_sizes"],
                        hidden_dim=int(cfg_data["hidden_dim"]),
                        dropout=float(cfg_data["dropout"]),
                    )
                    state = torch.load(pt_path, map_location="cpu", weights_only=True)
                    net.load_state_dict(state)
                    net.eval()
                    self._pt_model = net
                except (OSError, KeyError, RuntimeError, ValueError) as exc:
                    raise ModelLoadError(f"Failed to load PyTorch URLNet: {exc}") from exc

        logger.info(
            "Loaded models successfully (mode=%s, use_onnx=%s, ort_active=%s).",
            mode,
            self.config.use_onnx,
            self._ort_session is not None,
        )

    def _warmup(self) -> None:
        """Warm up inference engines so the first live request pays zero cold-start penalty."""
        for warm_url in ("https://www.google.com/docs", "http://login-verify.xyz/auth"):
            _ = self.predict(warm_url)
        with self._cache_lock:
            self._cache.clear()

    @staticmethod
    def _sigmoid_scalar(logit: float) -> float:
        clipped = max(min(logit, 50.0), -50.0)
        return float(1.0 / (1.0 + np.exp(-clipped)))

    def _predict_xgboost(self, features: dict[str, float]) -> float:
        if self._xgb_booster is None:
            raise ModelInferenceError("XGBoost booster is not loaded.")
        vec = np.array([features[name] for name in FEATURE_NAMES], dtype=np.float32).reshape(
            1, -1
        )
        return float(self._xgb_booster.inplace_predict(vec)[0])

    def _predict_urlnet(self, normalized_url: str) -> float:
        if self._tokenizer is None:
            raise ModelInferenceError("URLTokenizer is not loaded.")
        char_ids, word_ids = self._tokenizer.encode_single(normalized_url)
        if self._ort_session is not None:
            logits = self._ort_session.run(
                ["logits"],
                {"char_ids": char_ids[None, :], "word_ids": word_ids[None, :]},
            )[0]
            return self._sigmoid_scalar(float(np.asarray(logits).reshape(-1)[0]))
        if self._pt_model is not None:
            with torch.inference_mode():
                logit_t = self._pt_model(
                    torch.from_numpy(char_ids).unsqueeze(0),
                    torch.from_numpy(word_ids).unsqueeze(0),
                )
                return float(torch.sigmoid(logit_t).item())
        raise ModelInferenceError("Neither ONNXRuntime nor PyTorch URLNet is loaded.")

    def predict(self, raw_url: str) -> dict[str, Any]:
        """Classify a single URL and return verdict, score, reasons, and latency_ms."""
        start = time.perf_counter()
        normalized = normalize_url(raw_url)
        cache_key = f"{self.config.model_mode}:{normalized}"

        with self._cache_lock:
            cached_payload = self._cache.get(cache_key)
        if cached_payload is not None:
            response = dict(cached_payload)
            response["url"] = raw_url
            response["cached"] = True
            response["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 3)
            return response

        try:
            features = self.extractor.extract_dict(normalized)
            model_scores: dict[str, float] = {}
            mode = self.config.model_mode

            if mode in {"xgboost", "ensemble"}:
                xgb_prob = self._predict_xgboost(features)
                model_scores["xgboost"] = round(xgb_prob, 6)
            else:
                xgb_prob = 0.0

            if mode in {"urlnet", "ensemble"}:
                urlnet_prob = self._predict_urlnet(normalized)
                model_scores["urlnet"] = round(urlnet_prob, 6)
            else:
                urlnet_prob = 0.0

            if mode == "xgboost":
                risk_score = xgb_prob
                threshold = self._xgb_threshold
            elif mode == "urlnet":
                risk_score = urlnet_prob
                threshold = self._urlnet_threshold
            else:
                risk_score = self._xgb_weight * xgb_prob + self._urlnet_weight * urlnet_prob
                threshold = self._ensemble_threshold
        except (InvalidURLError, FeatureExtractionError, ModelInferenceError):
            raise
        except Exception as exc:
            raise ModelInferenceError(f"Inference failed for '{normalized}': {exc}") from exc

        is_phishing = risk_score >= threshold
        reasons = self.extractor.explain_signals(features)
        if is_phishing and not reasons:
            reasons.append(
                "Mô hình học sâu phát hiện cấu trúc ký tự/từ khóa bất thường "
                "đặc trưng của liên kết phishing"
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        payload: dict[str, Any] = {
            "url": raw_url,
            "normalized_url": normalized,
            "is_phishing": bool(is_phishing),
            "label": "phishing" if is_phishing else "benign",
            "risk_score": round(float(risk_score), 6),
            "threshold": round(float(threshold), 6),
            "model_mode": mode,
            "model_scores": model_scores,
            "reasons": reasons,
            "cached": False,
            "latency_ms": latency_ms,
        }

        with self._cache_lock:
            self._cache[cache_key] = dict(payload)

        return payload

    def predict_batch(self, raw_urls: Sequence[str]) -> dict[str, Any]:
        """Classify a batch of URLs (deduplicated) using preloaded models and TTLCache."""
        start = time.perf_counter()

        unique_urls: list[str] = []
        seen: set[str] = set()
        for item in raw_urls:
            trimmed = item.strip()
            if trimmed and trimmed not in seen:
                seen.add(trimmed)
                unique_urls.append(trimmed)

        results: list[dict[str, Any]] = []
        invalid_urls: list[dict[str, str]] = []
        for raw_url in unique_urls:
            try:
                results.append(self.predict(raw_url))
            except InvalidURLError as exc:
                invalid_urls.append({"url": raw_url, "error": str(exc)})

        total_scanned = len(results)
        phishing_count = sum(1 for r in results if bool(r["is_phishing"]))
        benign_count = total_scanned - phishing_count
        cache_hits = sum(1 for r in results if bool(r["cached"]))
        phishing_rate = (
            round((phishing_count / total_scanned) * 100.0, 2)
            if total_scanned > 0
            else 0.0
        )

        return {
            "summary": {
                "total_submitted": len(raw_urls),
                "unique_non_empty": len(unique_urls),
                "total_scanned": total_scanned,
                "invalid_count": len(invalid_urls),
                "benign_count": benign_count,
                "phishing_count": phishing_count,
                "phishing_rate_percent": phishing_rate,
                "cache_hits": cache_hits,
                "model_mode": self.config.model_mode,
                "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            },
            "results": results,
            "invalid_urls": invalid_urls,
        }

    def health_status(self) -> dict[str, Any]:
        """Return runtime status and loaded model metadata."""
        with self._cache_lock:
            cache_size = len(self._cache)
        return {
            "status": "ok",
            "model_mode": self.config.model_mode,
            "use_onnx": self.config.use_onnx,
            "onnx_active": self._ort_session is not None,
            "models_loaded": {
                "xgboost": self._xgb_booster is not None,
                "urlnet": self._ort_session is not None or self._pt_model is not None,
            },
            "ensemble_weights": {
                "xgboost": self._xgb_weight,
                "urlnet": self._urlnet_weight,
            },
            "cache_size": cache_size,
            "cache_maxsize": self.config.cache_maxsize,
            "max_batch_size": self.config.max_batch_size,
        }


def create_app(config: BackendConfig | None = None) -> Flask:
    """Create and configure the Flask application with preloaded models."""
    resolved_cfg = config if config is not None else BackendConfig.from_env()
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    service = PhishingModelService(resolved_cfg)
    app.extensions["model_service"] = service

    @app.get("/api/health")
    def health() -> tuple[Response, int]:
        return jsonify(service.health_status()), 200

    @app.post("/api/check-url")
    def check_url() -> tuple[Response, int]:
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "url" not in body:
            return (
                jsonify(
                    {
                        "error": "Request body must be JSON containing a 'url' field.",
                        "code": "BAD_REQUEST",
                    }
                ),
                400,
            )
        raw_url = body["url"]
        if not isinstance(raw_url, str):
            return (
                jsonify(
                    {
                        "error": "Field 'url' must be a string.",
                        "code": "BAD_REQUEST",
                    }
                ),
                400,
            )
        result = service.predict(raw_url)
        return jsonify(result), 200

    @app.post("/api/check-urls")
    def check_urls_batch() -> tuple[Response, int]:
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "urls" not in body:
            return (
                jsonify(
                    {
                        "error": "Request body must be JSON containing a 'urls' list.",
                        "code": "BAD_REQUEST",
                    }
                ),
                400,
            )
        raw_urls = body["urls"]
        if not isinstance(raw_urls, list) or len(raw_urls) == 0:
            return (
                jsonify(
                    {
                        "error": "Field 'urls' must be a non-empty list of URL strings.",
                        "code": "BAD_REQUEST",
                    }
                ),
                400,
            )
        max_batch = service.config.max_batch_size
        if len(raw_urls) > max_batch:
            return (
                jsonify(
                    {
                        "error": f"Batch size {len(raw_urls)} exceeds limit of {max_batch} URLs.",
                        "code": "BATCH_LIMIT_EXCEEDED",
                    }
                ),
                400,
            )
        if not all(isinstance(item, str) for item in raw_urls):
            return (
                jsonify(
                    {
                        "error": "All items in 'urls' must be strings.",
                        "code": "BAD_REQUEST",
                    }
                ),
                400,
            )
        batch_result = service.predict_batch(raw_urls)
        return jsonify(batch_result), 200

    @app.errorhandler(InvalidURLError)
    def handle_invalid_url(exc: InvalidURLError) -> tuple[Response, int]:
        return jsonify({"error": str(exc), "code": exc.code}), 422

    @app.errorhandler(ModelLoadError)
    def handle_model_load(exc: ModelLoadError) -> tuple[Response, int]:
        logger.error("Model load error: %s", exc)
        return jsonify({"error": str(exc), "code": exc.code}), 503

    @app.errorhandler(FeatureExtractionError)
    @app.errorhandler(ModelInferenceError)
    def handle_inference_error(
        exc: FeatureExtractionError | ModelInferenceError,
    ) -> tuple[Response, int]:
        logger.error("Inference error: %s", exc)
        return jsonify({"error": str(exc), "code": exc.code}), 500

    @app.errorhandler(Exception)
    def handle_unexpected_error(exc: Exception) -> tuple[Response, int]:
        logger.exception("Unhandled error in Flask API: %s", exc)
        return (
            jsonify({"error": "Internal server error.", "code": "INTERNAL_ERROR"}),
            500,
        )

    return app


def main() -> int:
    """Run the production Waitress WSGI server."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = BackendConfig.from_env()
    app = create_app(cfg)
    logger.info(
        "Starting Phishing Detection API at http://%s:%d (mode=%s, use_onnx=%s, threads=%d)",
        cfg.host,
        cfg.port,
        cfg.model_mode,
        cfg.use_onnx,
        cfg.threads,
    )
    serve(app, host=cfg.host, port=cfg.port, threads=cfg.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
