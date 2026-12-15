"""Integration tests for Flask REST API and Chrome Extension Manifest V3 CSP compliance."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from backend.app import BackendConfig, create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "ml_pipeline" / "artifacts"
EXTENSION_DIR = PROJECT_ROOT / "extension"


@pytest.fixture(scope="module")
def ensemble_client():  # type: ignore[no-untyped-def]
    cfg = BackendConfig(
        model_mode="ensemble",
        use_onnx=True,
        artifacts_dir=ARTIFACTS_DIR,
    )
    app = create_app(cfg)
    app.config["TESTING"] = True
    return app.test_client()


def test_health_endpoint(ensemble_client) -> None:  # type: ignore[no-untyped-def]
    resp = ensemble_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_mode"] == "ensemble"
    assert data["use_onnx"] is True
    assert data["onnx_active"] is True
    assert data["models_loaded"]["xgboost"] is True
    assert data["models_loaded"]["urlnet"] is True


def test_check_url_benign_and_phishing_with_reasons_and_cache(
    ensemble_client,  # type: ignore[no-untyped-def]
) -> None:
    for benign_url in (
        "https://www.wikipedia.org/wiki/Python",
        "https://github.com/torvalds/linux",
        "https://docs.python.org/3/library/os.html",
    ):
        benign_resp = ensemble_client.post("/api/check-url", json={"url": benign_url})
        assert benign_resp.status_code == 200
        benign_data = benign_resp.get_json()
        assert benign_data["is_phishing"] is False, f"False positive on {benign_url}"
        assert benign_data["label"] == "benign"
        assert isinstance(benign_data["reasons"], list)
        assert benign_data["latency_ms"] < 100.0

    phish_url = "http://paypal-verify-account.xyz/login/confirm?session=998877"
    phish_resp = ensemble_client.post("/api/check-url", json={"url": phish_url})
    assert phish_resp.status_code == 200
    phish_data = phish_resp.get_json()
    assert phish_data["is_phishing"] is True
    assert phish_data["label"] == "phishing"
    assert phish_data["cached"] is False
    assert len(phish_data["reasons"]) >= 1
    assert phish_data["latency_ms"] < 100.0

    # Repeat same URL -> should hit TTLCache
    cached_resp = ensemble_client.post("/api/check-url", json={"url": phish_url})
    assert cached_resp.status_code == 200
    cached_data = cached_resp.get_json()
    assert cached_data["cached"] is True
    assert cached_data["is_phishing"] is True
    assert cached_data["latency_ms"] < 50.0


def test_check_url_error_handling(ensemble_client) -> None:  # type: ignore[no-untyped-def]
    missing_json = ensemble_client.post(
        "/api/check-url", data="not json", content_type="text/plain"
    )
    assert missing_json.status_code == 400
    assert missing_json.get_json()["code"] == "BAD_REQUEST"

    missing_url = ensemble_client.post("/api/check-url", json={"link": "https://example.com"})
    assert missing_url.status_code == 400

    non_str_url = ensemble_client.post("/api/check-url", json={"url": 12345})
    assert non_str_url.status_code == 400

    bad_scheme = ensemble_client.post("/api/check-url", json={"url": "javascript:alert(1)"})
    assert bad_scheme.status_code == 422
    assert bad_scheme.get_json()["code"] == "INVALID_URL"


@pytest.mark.parametrize("mode", ["xgboost", "urlnet"])
def test_individual_model_modes(mode: str) -> None:
    cfg = BackendConfig(
        model_mode=mode,
        use_onnx=True,
        artifacts_dir=ARTIFACTS_DIR,
    )
    app = create_app(cfg)
    client = app.test_client()

    resp = client.post(
        "/api/check-url",
        json={"url": "http://192.168.10.25:8080/secure/login.php?id=9911"},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["model_mode"] == mode
    assert mode in data["model_scores"]
    assert isinstance(data["reasons"], list)
    assert data["latency_ms"] < 100.0


def test_check_urls_batch_mixed_summary_and_cache(
    ensemble_client,  # type: ignore[no-untyped-def]
) -> None:
    mixed_urls = [
        "https://www.wikipedia.org/wiki/Python",
        "https://github.com/torvalds/linux",
        "http://paypal-verify-account.xyz/login/confirm?session=998877",
        "http://192.168.10.25:8080/secure/login.php?id=9911",
        "https://www.wikipedia.org/wiki/Python",
        "   ",
        "javascript:alert(1)",
    ]
    resp = ensemble_client.post("/api/check-urls", json={"urls": mixed_urls})
    assert resp.status_code == 200
    data = resp.get_json()

    summary = data["summary"]
    assert summary["total_submitted"] == 7
    assert summary["unique_non_empty"] == 5
    assert summary["total_scanned"] == 4
    assert summary["invalid_count"] == 1
    assert summary["benign_count"] == 2
    assert summary["phishing_count"] == 2
    assert summary["phishing_rate_percent"] == 50.0
    assert summary["total_latency_ms"] >= 0.0
    assert len(data["results"]) == 4
    assert len(data["invalid_urls"]) == 1

    for item in data["results"]:
        assert "url" in item
        assert "is_phishing" in item
        assert "risk_score" in item
        assert "xgboost" in item["model_scores"]
        assert "urlnet" in item["model_scores"]
        assert isinstance(item["reasons"], list)

    # Second identical batch should serve all 4 valid URLs from TTLCache
    cached_resp = ensemble_client.post("/api/check-urls", json={"urls": mixed_urls[:4]})
    assert cached_resp.status_code == 200
    cached_data = cached_resp.get_json()
    assert cached_data["summary"]["cache_hits"] == 4
    assert all(item["cached"] is True for item in cached_data["results"])


def test_check_urls_batch_validation_errors(
    ensemble_client,  # type: ignore[no-untyped-def]
) -> None:
    bad_ct = ensemble_client.post("/api/check-urls", data="not json", content_type="text/plain")
    assert bad_ct.status_code == 400
    assert bad_ct.get_json()["code"] == "BAD_REQUEST"

    missing_key = ensemble_client.post("/api/check-urls", json={"url": "https://example.com"})
    assert missing_key.status_code == 400

    empty_list = ensemble_client.post("/api/check-urls", json={"urls": []})
    assert empty_list.status_code == 400

    non_str_item = ensemble_client.post("/api/check-urls", json={"urls": ["https://a.com", 99]})
    assert non_str_item.status_code == 400

    over_limit = ensemble_client.post(
        "/api/check-urls",
        json={"urls": [f"https://example{i}.com" for i in range(51)]},
    )
    assert over_limit.status_code == 400
    assert over_limit.get_json()["code"] == "BATCH_LIMIT_EXCEEDED"


def test_chrome_extension_mv3_and_csp_compliance() -> None:
    manifest_path = EXTENSION_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert manifest["background"]["service_worker"] == "background.js"
    assert manifest["action"]["default_popup"] == "popup.html"

    for required_file in (
        "background.js",
        "popup.html",
        "popup.css",
        "popup.js",
        "blocked.html",
        "blocked.js",
        "icons/icon16.png",
        "icons/icon48.png",
        "icons/icon128.png",
    ):
        assert (EXTENSION_DIR / required_file).exists(), f"Missing extension file: {required_file}"

    popup_html = (EXTENSION_DIR / "popup.html").read_text(encoding="utf-8")
    assert 'href="popup.css"' in popup_html
    assert 'src="popup.js"' in popup_html

    # Verify zero inline <script> blocks in HTML files (Manifest V3 CSP requirement)
    inline_script_re = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>", re.IGNORECASE)
    for html_name in ("popup.html", "blocked.html"):
        html_content = (EXTENSION_DIR / html_name).read_text(encoding="utf-8")
        assert inline_script_re.search(html_content) is None, (
            f"Inline script found in {html_name}"
        )
