"""Download or generate raw phishing and benign URL datasets with full provenance.

Supports:
- Real feeds: OpenPhish, PhishTank (with public GitHub phishing list backup),
  and Alexa Top 1M archive with automatic fallback to Tranco Top 1M.
- Fast sample mode (``--mode sample`` / ``--offline-sample``) strictly for
  unit/smoke testing (marked ``contains_synthetic_data: true`` in provenance).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import random
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from ml_pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)

OPENPHISH_URLS: tuple[str, ...] = (
    "https://openphish.com/feed.txt",
    "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt",
)
PHISHTANK_PUBLIC_URL = "https://data.phishtank.com/data/online-valid.csv"
PHISHING_DB_BACKUP_URL = (
    "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/"
    "phishing-links-ACTIVE.txt"
)
ALEXA_ARCHIVE_URL = "https://s3.amazonaws.com/alexa-static/top-1m.csv.zip"
TRANCO_TOP_1M_URL = "https://tranco-list.eu/top-1m.csv.zip"

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "phishing-detection-system/0.1 (research-pipeline)"
}


@dataclass
class SourceDownloadRecord:
    """Provenance record for a single downloaded or local raw dataset source."""

    source_name: str
    label: int | None
    source_url: str
    downloaded_at_utc: str
    local_file: str
    raw_count: int
    dropped_invalid_count: int = 0
    dropped_duplicate_count: int = 0
    dropped_conflicting_count: int = 0
    clean_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize record as a JSON-compatible dictionary."""
        return asdict(self)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _http_get_bytes(
    url: str,
    *,
    timeout: int = 30,
    headers: dict[str, str] | None = None,
) -> bytes:
    """Fetch raw bytes from a URL with explicit timeout and status check."""
    merged_headers = dict(DEFAULT_HEADERS)
    if headers:
        merged_headers.update(headers)
    response = requests.get(url, timeout=timeout, headers=merged_headers)
    response.raise_for_status()
    return response.content


def _count_nonempty_lines(path: Path) -> int:
    return sum(
        1
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def _count_csv_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        first = next(reader, None)
        if first is None:
            return 0
        count = 0
        lowered = [c.strip().lower() for c in first]
        if "url" not in lowered and "domain" not in lowered:
            count += 1
        for row in reader:
            if row and any(cell.strip() for cell in row):
                count += 1
        return count


def download_openphish(
    raw_dir: Path,
    *,
    max_urls: int = 0,
    force: bool = False,
) -> tuple[Path | None, SourceDownloadRecord | None]:
    """Download OpenPhish community text feed into ``raw_dir/openphish.txt``."""
    dest = raw_dir / "openphish.txt"
    if dest.exists() and not force:
        raw_count = _count_nonempty_lines(dest)
        logger.info("Using existing OpenPhish file: %s (%d rows)", dest, raw_count)
        return dest, SourceDownloadRecord(
            source_name="openphish",
            label=1,
            source_url=f"local_file:{dest.name}",
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(dest),
            raw_count=raw_count,
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    for url in OPENPHISH_URLS:
        try:
            content = _http_get_bytes(url, timeout=30)
            lines = [line.strip() for line in content.decode("utf-8", errors="ignore").splitlines()]
            valid_lines = [line for line in lines if line and not line.startswith("#")]
            if max_urls > 0:
                valid_lines = valid_lines[:max_urls]
            if not valid_lines:
                continue
            dest.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
            logger.info("Downloaded %d OpenPhish URLs from %s to %s", len(valid_lines), url, dest)
            return dest, SourceDownloadRecord(
                source_name="openphish",
                label=1,
                source_url=url,
                downloaded_at_utc=_utc_now_iso(),
                local_file=str(dest),
                raw_count=len(valid_lines),
            )
        except (requests.RequestException, UnicodeDecodeError, OSError) as exc:
            logger.warning("Failed to download OpenPhish from %s: %s", url, exc)
    return None, None


def download_phishtank(
    raw_dir: Path,
    *,
    app_key: str | None = None,
    force: bool = False,
) -> tuple[Path | None, SourceDownloadRecord | None]:
    """Download PhishTank verified online CSV if accessible."""
    dest = raw_dir / "phishtank.csv"
    if dest.exists() and not force:
        raw_count = _count_csv_data_rows(dest)
        logger.info("Using existing PhishTank file: %s (%d rows)", dest, raw_count)
        return dest, SourceDownloadRecord(
            source_name="phishtank",
            label=1,
            source_url=f"local_file:{dest.name}",
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(dest),
            raw_count=raw_count,
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    resolved_key = app_key if app_key is not None else os.getenv("PHISHTANK_APP_KEY", "").strip()
    url = (
        f"https://data.phishtank.com/data/{resolved_key}/online-valid.csv"
        if resolved_key
        else PHISHTANK_PUBLIC_URL
    )
    redacted_url = (
        "https://data.phishtank.com/data/<PHISHTANK_APP_KEY>/online-valid.csv"
        if resolved_key
        else PHISHTANK_PUBLIC_URL
    )
    try:
        content = _http_get_bytes(
            url,
            timeout=45,
            headers={"User-Agent": "phishtank/phishing-detection-system"},
        )
        text = content.decode("utf-8", errors="ignore")
        lines = text.splitlines()
        if not lines or "url" not in lines[0].lower():
            logger.warning("Unexpected PhishTank CSV header; skipping.")
            return None, None
        dest.write_text(text, encoding="utf-8")
        raw_count = _count_csv_data_rows(dest)
        logger.info("Downloaded %d PhishTank records to %s", raw_count, dest)
        return dest, SourceDownloadRecord(
            source_name="phishtank",
            label=1,
            source_url=redacted_url,
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(dest),
            raw_count=raw_count,
        )
    except (requests.RequestException, IndexError, OSError) as exc:
        logger.warning("Could not download PhishTank feed (%s): %s", redacted_url, exc)
        return None, None


def download_phishing_backup(
    raw_dir: Path,
    *,
    max_urls: int = 30000,
    force: bool = False,
) -> tuple[Path | None, SourceDownloadRecord | None]:
    """Download backup active phishing URL feed if PhishTank is rate-limited."""
    dest = raw_dir / "phishing_database_backup.txt"
    if dest.exists() and not force:
        raw_count = _count_nonempty_lines(dest)
        logger.info("Using existing phishing backup file: %s (%d rows)", dest, raw_count)
        return dest, SourceDownloadRecord(
            source_name="phishing_database",
            label=1,
            source_url=f"local_file:{dest.name}",
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(dest),
            raw_count=raw_count,
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        content = _http_get_bytes(PHISHING_DB_BACKUP_URL, timeout=60)
        lines = [
            line.strip()
            for line in content.decode("utf-8", errors="ignore").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if max_urls > 0:
            lines = lines[:max_urls]
        dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Downloaded %d backup phishing URLs to %s", len(lines), dest)
        return dest, SourceDownloadRecord(
            source_name="phishing_database",
            label=1,
            source_url=PHISHING_DB_BACKUP_URL,
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(dest),
            raw_count=len(lines),
        )
    except (requests.RequestException, OSError) as exc:
        logger.warning("Failed to download backup phishing feed: %s", exc)
        return None, None


def _extract_top_domains_zip(zip_bytes: bytes, max_rows: int) -> list[tuple[str, str]]:
    """Extract (rank, domain) rows from a top-1m CSV zip archive."""
    rows: list[tuple[str, str]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        target_name = csv_names[0] if csv_names else archive.namelist()[0]
        with archive.open(target_name) as handle:
            text_stream = io.TextIOWrapper(handle, encoding="utf-8", errors="ignore")
            reader = csv.reader(text_stream)
            for row in reader:
                if len(row) < 2:
                    continue
                rank, domain = row[0].strip(), row[1].strip()
                if not domain or domain.lower() == "domain":
                    continue
                rows.append((rank, domain))
                if max_rows > 0 and len(rows) >= max_rows:
                    break
    return rows


def _write_top_domains_csv(dest: Path, rows: Sequence[tuple[str, str]]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "domain"])
        writer.writerows(rows)
    return dest


def download_benign_top_sites(
    raw_dir: Path,
    *,
    max_benign: int = 30000,
    force: bool = False,
) -> tuple[Path | None, SourceDownloadRecord | None]:
    """Load local Alexa Top 1M or download Alexa archive with Tranco Top 1M fallback."""
    alexa_dest = raw_dir / "alexa_top1m.csv"
    tranco_dest = raw_dir / "tranco_top1m.csv"

    if alexa_dest.exists() and not force:
        raw_count = _count_csv_data_rows(alexa_dest)
        logger.info("Using existing local Alexa Top 1M file: %s (%d rows)", alexa_dest, raw_count)
        return alexa_dest, SourceDownloadRecord(
            source_name="alexa_top1m",
            label=0,
            source_url=f"local_file:{alexa_dest.name}",
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(alexa_dest),
            raw_count=raw_count,
        )
    if tranco_dest.exists() and not force:
        raw_count = _count_csv_data_rows(tranco_dest)
        logger.info("Using existing local Tranco Top 1M file: %s (%d rows)", tranco_dest, raw_count)
        return tranco_dest, SourceDownloadRecord(
            source_name="tranco_top1m",
            label=0,
            source_url=f"local_file:{tranco_dest.name}",
            downloaded_at_utc=_utc_now_iso(),
            local_file=str(tranco_dest),
            raw_count=raw_count,
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    # 1) Try public Alexa archive mirror first
    try:
        zip_bytes = _http_get_bytes(ALEXA_ARCHIVE_URL, timeout=45)
        rows = _extract_top_domains_zip(zip_bytes, max_benign)
        if rows:
            _write_top_domains_csv(alexa_dest, rows)
            logger.info("Downloaded %d Alexa archive domains to %s", len(rows), alexa_dest)
            return alexa_dest, SourceDownloadRecord(
                source_name="alexa_top1m",
                label=0,
                source_url=ALEXA_ARCHIVE_URL,
                downloaded_at_utc=_utc_now_iso(),
                local_file=str(alexa_dest),
                raw_count=len(rows),
            )
    except (requests.RequestException, zipfile.BadZipFile, IndexError, OSError) as exc:
        logger.warning(
            "Alexa Top 1M unavailable (%s). Falling back to Tranco Top 1M.", exc
        )

    # 2) Automatic fallback to Tranco Top 1M
    try:
        zip_bytes = _http_get_bytes(TRANCO_TOP_1M_URL, timeout=60)
        rows = _extract_top_domains_zip(zip_bytes, max_benign)
        if rows:
            _write_top_domains_csv(tranco_dest, rows)
            logger.info("Downloaded %d Tranco Top 1M domains to %s", len(rows), tranco_dest)
            return tranco_dest, SourceDownloadRecord(
                source_name="tranco_top1m",
                label=0,
                source_url=TRANCO_TOP_1M_URL,
                downloaded_at_utc=_utc_now_iso(),
                local_file=str(tranco_dest),
                raw_count=len(rows),
            )
    except (requests.RequestException, zipfile.BadZipFile, IndexError, OSError) as exc:
        logger.error("Failed to download Tranco Top 1M fallback: %s", exc)
    return None, None


def _write_provenance(
    provenance_path: Path,
    *,
    mode: str,
    contains_synthetic_data: bool,
    records: Sequence[SourceDownloadRecord],
) -> Path:
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "mode": mode,
        "contains_synthetic_data": contains_synthetic_data,
        "generated_at_utc": _utc_now_iso(),
        "processed_at_utc": None,
        "sources": [rec.to_dict() for rec in records],
        "totals": {
            "raw_count": sum(rec.raw_count for rec in records),
            "dropped_invalid_count": 0,
            "dropped_duplicate_count": 0,
            "dropped_conflicting_count": 0,
            "clean_count": 0,
        },
        "preprocessing": None,
    }
    provenance_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Recorded data provenance at %s", provenance_path)
    return provenance_path


def generate_synthetic_sample(
    output_path: Path,
    *,
    sample_size: int = 2000,
    seed: int = 42,
) -> Path:
    """Deterministically generate a balanced, zero-overlap sample dataset for smoke tests."""
    rng = random.Random(seed)
    n_per_class = max(sample_size // 2, 10)

    brands = ["paypal", "apple", "microsoft", "google", "amazon", "chase", "binance", "netflix"]
    bad_tlds = ["xyz", "top", "click", "icu", "online", "tk", "shop", "buzz"]
    bad_paths = [
        "/login/verify-account",
        "/signin/webscr?cmd=_account-update&session=",
        "/security/confirm-billing/auth?token=",
        "/wallet/unlock/otp?ref=",
        "/oauth2/authorize/recover?id=",
    ]
    shorteners = ["bit.ly", "tinyurl.com", "cutt.ly", "rb.gy"]

    good_tlds = ["com", "org", "edu", "net", "io", "gov"]
    good_words = [
        "library",
        "portal",
        "research",
        "academy",
        "journal",
        "studio",
        "cloud",
        "docs",
        "museum",
        "science",
    ]
    good_paths = [
        "",
        "/about",
        "/docs/getting-started",
        "/news/2026/summary",
        "/products/catalog?page=2&sort=asc",
        "/research/publications/index.html",
    ]

    rows: list[tuple[str, int, str]] = []

    for idx in range(n_per_class):
        pattern = idx % 5
        brand = brands[idx % len(brands)]
        tld = bad_tlds[idx % len(bad_tlds)]
        suffix_id = f"{idx:04d}{rng.randint(10, 99)}"

        if pattern == 0:
            url = (
                f"http://{brand}-secure-{suffix_id}.{tld}"
                f"{bad_paths[idx % len(bad_paths)]}{suffix_id}"
            )
        elif pattern == 1:
            url = (
                f"http://{brand}.com.verify-{suffix_id}.auth-portal.{tld}"
                f"/login/confirm?user=u{suffix_id}"
            )
        elif pattern == 2:
            octet_c = (idx % 240) + 10
            octet_d = rng.randint(1, 250)
            url = f"http://192.168.{octet_c}.{octet_d}:8080/secure/login.php?id={suffix_id}"
        elif pattern == 3:
            url = (
                f"http://xn--{brand}-{suffix_id}.{tld}"
                f"/account//verify%20session/{suffix_id}"
            )
        else:
            short_host = shorteners[idx % len(shorteners)]
            url = f"https://{short_host}/verify-{brand}-{suffix_id}"
        rows.append((url, 1, "synthetic_sample_phishing"))

    for idx in range(n_per_class):
        word_a = good_words[idx % len(good_words)]
        word_b = good_words[(idx * 3 + 1) % len(good_words)]
        tld = good_tlds[idx % len(good_tlds)]
        domain = f"{word_a}-{word_b}-{idx:04d}.{tld}"
        scheme = "https" if idx % 5 != 0 else "http"
        subdomain = "www." if idx % 3 == 0 else ""
        path = good_paths[idx % len(good_paths)]
        url = f"{scheme}://{subdomain}{domain}{path}"
        rows.append((url, 0, "synthetic_sample_benign"))

    rng.shuffle(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "label", "source"])
        writer.writerows(rows)
    logger.info("Generated %d balanced synthetic sample URLs at %s", len(rows), output_path)
    return output_path


def build_sample_dataset(
    raw_dir: Path,
    *,
    sample_size: int = 2000,
    offline_sample: bool = False,
    seed: int = 42,
    provenance_path: Path | None = None,
) -> Path:
    """Create ``raw_dir/sample_dataset.csv`` from live feeds or offline smoke-test generator."""
    output_path = raw_dir / "sample_dataset.csv"
    resolved_provenance = provenance_path or (raw_dir.parent / "data_provenance.json")

    if offline_sample:
        generate_synthetic_sample(output_path, sample_size=sample_size, seed=seed)
        n_rows = _count_csv_data_rows(output_path)
        _write_provenance(
            resolved_provenance,
            mode="sample_offline",
            contains_synthetic_data=True,
            records=[
                SourceDownloadRecord(
                    source_name="synthetic_sample_phishing",
                    label=1,
                    source_url="synthetic://offline_sample_generator",
                    downloaded_at_utc=_utc_now_iso(),
                    local_file=str(output_path),
                    raw_count=n_rows // 2,
                ),
                SourceDownloadRecord(
                    source_name="synthetic_sample_benign",
                    label=0,
                    source_url="synthetic://offline_sample_generator",
                    downloaded_at_utc=_utc_now_iso(),
                    local_file=str(output_path),
                    raw_count=n_rows - (n_rows // 2),
                ),
            ],
        )
        return output_path

    n_per_class = max(sample_size // 2, 10)
    rng = random.Random(seed)
    phishing_urls: list[tuple[str, str]] = []
    benign_urls: list[tuple[str, str]] = []
    records: list[SourceDownloadRecord] = []

    openphish_path, openphish_rec = download_openphish(raw_dir)
    if openphish_rec is not None:
        records.append(openphish_rec)
    if openphish_path and openphish_path.exists():
        for line in openphish_path.read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if clean:
                phishing_urls.append((clean, "openphish"))

    if len(phishing_urls) < n_per_class:
        backup_path, backup_rec = download_phishing_backup(
            raw_dir, max_urls=max(n_per_class * 2, 2000)
        )
        if backup_rec is not None:
            records.append(backup_rec)
        if backup_path and backup_path.exists():
            for line in backup_path.read_text(encoding="utf-8").splitlines():
                clean = line.strip()
                if clean:
                    phishing_urls.append((clean, "phishing_database"))

    benign_path, benign_rec = download_benign_top_sites(
        raw_dir, max_benign=max(n_per_class * 2, 2000)
    )
    if benign_rec is not None:
        records.append(benign_rec)
    if benign_path and benign_path.exists():
        with benign_path.open("r", encoding="utf-8", errors="ignore") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for row in reader:
                if len(row) >= 2 and row[1].strip():
                    benign_urls.append((f"https://{row[1].strip()}", benign_path.stem))

    if len(phishing_urls) < 10 or len(benign_urls) < 10:
        logger.warning(
            "Insufficient live sample data (phishing=%d, benign=%d); "
            "falling back to offline sample.",
            len(phishing_urls),
            len(benign_urls),
        )
        return build_sample_dataset(
            raw_dir,
            sample_size=sample_size,
            offline_sample=True,
            seed=seed,
            provenance_path=resolved_provenance,
        )

    rng.shuffle(phishing_urls)
    rng.shuffle(benign_urls)
    chosen_phish = phishing_urls[:n_per_class]
    chosen_benign = benign_urls[:n_per_class]

    combined: list[tuple[str, int, str]] = [
        (url, 1, src) for url, src in chosen_phish
    ] + [(url, 0, src) for url, src in chosen_benign]
    rng.shuffle(combined)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "label", "source"])
        writer.writerows(combined)
    _write_provenance(
        resolved_provenance,
        mode="sample_live",
        contains_synthetic_data=False,
        records=records,
    )
    logger.info("Saved %d sampled live URLs to %s", len(combined), output_path)
    return output_path


def download_real_datasets(
    raw_dir: Path,
    *,
    max_benign: int = 30000,
    max_phishing: int = 30000,
    force: bool = False,
    provenance_path: Path | None = None,
) -> dict[str, Path | None]:
    """Download all real-world phishing and benign feeds and record ``data_provenance.json``."""
    records: list[SourceDownloadRecord] = []

    openphish, openphish_rec = download_openphish(
        raw_dir, max_urls=max_phishing, force=force
    )
    if openphish_rec is not None:
        records.append(openphish_rec)

    phishtank, phishtank_rec = download_phishtank(raw_dir, force=force)
    if phishtank_rec is not None:
        records.append(phishtank_rec)

    backup: Path | None = None
    if phishtank is None:
        backup, backup_rec = download_phishing_backup(
            raw_dir, max_urls=max_phishing, force=force
        )
        if backup_rec is not None:
            records.append(backup_rec)

    benign, benign_rec = download_benign_top_sites(
        raw_dir, max_benign=max_benign, force=force
    )
    if benign_rec is not None:
        records.append(benign_rec)

    resolved_provenance = provenance_path or (raw_dir.parent / "data_provenance.json")
    _write_provenance(
        resolved_provenance,
        mode="real",
        contains_synthetic_data=False,
        records=records,
    )

    return {
        "openphish": openphish,
        "phishtank": phishtank,
        "phishing_backup": backup,
        "benign_top_sites": benign,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset downloading."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Download PhishTank/OpenPhish/Alexa(Tranco) datasets or build sample data."
    )
    parser.add_argument(
        "--mode",
        choices=["real", "sample"],
        default="real",
        help="Download real feeds or create a smaller sample dataset for smoke tests.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=defaults.raw_dir,
        help="Target directory for raw datasets (default: data/raw).",
    )
    parser.add_argument(
        "--provenance-path",
        type=Path,
        default=defaults.provenance_path,
        help="Output path for data_provenance.json.",
    )
    parser.add_argument(
        "--max-benign",
        type=int,
        default=30000,
        help="Maximum number of benign top domains to keep (default: 30000).",
    )
    parser.add_argument(
        "--max-phishing",
        type=int,
        default=30000,
        help="Maximum number of phishing URLs to keep per large feed (default: 30000).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="Total URLs when --mode sample is used (default: 2000).",
    )
    parser.add_argument(
        "--offline-sample",
        action="store_true",
        help="Generate synthetic sample dataset locally without network requests.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw files even if they already exist locally.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for dataset downloading."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    if args.mode == "sample":
        build_sample_dataset(
            args.raw_dir,
            sample_size=args.sample_size,
            offline_sample=args.offline_sample,
            provenance_path=args.provenance_path,
        )
        return 0

    results = download_real_datasets(
        args.raw_dir,
        max_benign=args.max_benign,
        max_phishing=args.max_phishing,
        force=args.force,
        provenance_path=args.provenance_path,
    )
    has_phish = any(
        results[key] is not None for key in ("openphish", "phishtank", "phishing_backup")
    )
    has_benign = results["benign_top_sites"] is not None
    if not has_phish or not has_benign:
        logger.error(
            "Dataset download incomplete (has_phish=%s, has_benign=%s).",
            has_phish,
            has_benign,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
