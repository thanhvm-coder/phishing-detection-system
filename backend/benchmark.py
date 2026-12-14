"""Live HTTP latency benchmark for the running Flask API (< 200ms/request KPI).

Sends 500 real HTTP POST requests to ``/api/check-url`` (mix of unseen URLs from
``data/processed/test.parquet`` and repeated cache-hit URLs) and persists
observed measurements to ``ml_pipeline/results/latency_benchmark.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ml_pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)


def _wait_for_health(
    session: requests.Session,
    base_url: str,
    *,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_sec
    health_url = f"{base_url.rstrip('/')}/api/health"
    last_error: str = ""
    while time.perf_counter() < deadline:
        try:
            resp = session.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                data: dict[str, Any] = resp.json()
                return data
            last_error = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Backend health check failed at {health_url}: {last_error}")


def _summarize_latencies(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_benchmark(
    *,
    base_url: str = "http://127.0.0.1:5000",
    num_requests: int = 500,
    cache_miss_ratio: float = 0.80,
    test_parquet: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Execute ``num_requests`` HTTP requests against ``/api/check-url`` and save JSON report."""
    if not test_parquet.exists():
        raise FileNotFoundError(f"Test dataset not found at '{test_parquet}'.")

    test_df = pd.read_parquet(test_parquet)
    unique_count = max(1, min(int(num_requests * cache_miss_ratio), len(test_df)))
    repeat_count = max(0, num_requests - unique_count)

    sample_df = test_df.sample(n=unique_count, random_state=42)
    unique_urls = sample_df["normalized_url"].astype(str).tolist()
    repeat_urls = [unique_urls[i % len(unique_urls)] for i in range(repeat_count)]
    workload_urls = unique_urls + repeat_urls

    check_url = f"{base_url.rstrip('/')}/api/check-url"
    all_http_ms: list[float] = []
    miss_http_ms: list[float] = []
    hit_http_ms: list[float] = []
    server_ms: list[float] = []
    errors: list[str] = []

    with requests.Session() as session:
        health_snapshot = _wait_for_health(session, base_url)
        logger.info("Connected to backend: %s", json.dumps(health_snapshot))

        for url in workload_urls:
            t0 = time.perf_counter()
            try:
                resp = session.post(check_url, json={"url": url}, timeout=5.0)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    errors.append(f"HTTP {resp.status_code}: {resp.text[:120]}")
                    continue
                payload = resp.json()
            except (requests.RequestException, ValueError) as exc:
                errors.append(str(exc))
                continue

            all_http_ms.append(elapsed_ms)
            server_ms.append(float(payload.get("latency_ms", elapsed_ms)))
            if bool(payload.get("cached", False)):
                hit_http_ms.append(elapsed_ms)
            else:
                miss_http_ms.append(elapsed_ms)

    overall_stats = _summarize_latencies(all_http_ms)
    miss_stats = _summarize_latencies(miss_http_ms)
    hit_stats = _summarize_latencies(hit_http_ms)
    server_stats = _summarize_latencies(server_ms)

    kpi_target_ms = 200.0
    report: dict[str, Any] = {
        "benchmarked_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "requested_count": num_requests,
        "success_count": len(all_http_ms),
        "error_count": len(errors),
        "errors_sample": errors[:5],
        "kpi_target_ms": kpi_target_ms,
        "kpi_pass": {
            "mean_lt_200ms": bool(float(overall_stats["mean_ms"]) < kpi_target_ms),
            "p95_lt_200ms": bool(float(overall_stats["p95_ms"]) < kpi_target_ms),
            "max_lt_200ms": bool(float(overall_stats["max_ms"]) < kpi_target_ms),
            "zero_errors": len(errors) == 0,
        },
        "health_snapshot": health_snapshot,
        "overall_http_ms": overall_stats,
        "cache_miss_http_ms": miss_stats,
        "cache_hit_http_ms": hit_stats,
        "overall_server_ms": server_stats,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Benchmark complete (%d/%d OK): mean=%.2fms, P50=%.2fms, P95=%.2fms, max=%.2fms",
        report["success_count"],
        num_requests,
        overall_stats["mean_ms"],
        overall_stats["p50_ms"],
        overall_stats["p95_ms"],
        overall_stats["max_ms"],
    )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live HTTP latency benchmarking."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(description="Benchmark live Flask API latency.")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:5000")
    parser.add_argument("--num-requests", type=int, default=500)
    parser.add_argument("--cache-miss-ratio", type=float, default=0.80)
    parser.add_argument(
        "--test-parquet",
        type=Path,
        default=defaults.processed_dir / "test.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=defaults.results_dir / "latency_benchmark.json",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for live HTTP latency benchmark."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    report = run_benchmark(
        base_url=args.base_url,
        num_requests=args.num_requests,
        cache_miss_ratio=args.cache_miss_ratio,
        test_parquet=args.test_parquet,
        output_path=args.output,
    )
    if report["error_count"] > 0 or not report["kpi_pass"]["p95_lt_200ms"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
