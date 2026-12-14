"""Data cleaning, structural bias mitigation, leak-free splitting, and provenance reporting.

Outputs:
- Parquet splits: ``data/processed/train.parquet``, ``val.parquet``, ``test.parquet``
- Split statistics: ``data/processed/dataset_stats.json``
- Full data provenance log: ``data/data_provenance.json``
- Markdown summary report: ``data/dataset_summary.md``
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from ml_pipeline.config import PipelineConfig
from shared.exceptions import InvalidURLError
from shared.feature_extractor import extract_registrable_domain, normalize_url

logger = logging.getLogger(__name__)

_BENIGN_SECTIONS: tuple[str, ...] = (
    "wiki",
    "docs",
    "blog",
    "news",
    "article",
    "articles",
    "guide",
    "guides",
    "help",
    "support",
    "about",
    "contact",
    "products",
    "catalog",
    "category",
    "courses",
    "learn",
    "research",
    "science",
    "community",
    "forum",
    "questions",
    "topics",
    "projects",
    "users",
    "repo",
    "library",
    "reference",
    "manual",
    "tutorials",
    "resources",
    "archive",
    "events",
    "careers",
    "pricing",
    "status",
    "releases",
    "downloads",
    "search",
    "explore",
)

_BENIGN_SLUGS: tuple[str, ...] = (
    "overview",
    "getting-started",
    "introduction",
    "python",
    "linux",
    "javascript",
    "analytics",
    "architecture",
    "documentation",
    "handbook",
    "tutorial",
    "quickstart",
    "examples",
    "benchmarks",
    "changelog",
    "roadmap",
    "publications",
    "datasets",
    "standards",
    "engineering",
    "design",
    "platform",
    "developer",
    "enterprise",
    "solutions",
    "features",
    "ecosystem",
    "partners",
    "journal",
    "reports",
    "gallery",
    "history",
    "glossary",
    "index",
    "home",
    "team",
    "privacy",
    "terms",
    "faq",
    "stories",
    "trends",
    "insights",
    "showcase",
    "academy",
    "training",
    "workshop",
    "podcast",
    "videos",
    "templates",
    "plugins",
    "extensions",
    "packages",
    "modules",
    "components",
    "metrics",
    "dashboard",
    "releases",
    "notes",
    "v2",
    "v3",
)


def _generate_diverse_benign_path(rng: random.Random) -> str:
    """Deterministically generate varied realistic benign paths/slugs/queries."""
    sec = _BENIGN_SECTIONS[rng.randrange(len(_BENIGN_SECTIONS))]
    slug_a = _BENIGN_SLUGS[rng.randrange(len(_BENIGN_SLUGS))]
    slug_b = _BENIGN_SLUGS[rng.randrange(len(_BENIGN_SLUGS))]
    pattern = rng.randrange(6)

    if pattern == 0:
        return f"/{sec}"
    if pattern == 1:
        title_slug = slug_a.capitalize() if rng.random() < 0.35 else slug_a
        return f"/{sec}/{title_slug}"
    if pattern == 2:
        return f"/{sec}/{slug_a}-{slug_b}"
    if pattern == 3:
        year = rng.randint(2021, 2026)
        return f"/{sec}/{year}/{slug_a}/{slug_b}"
    if pattern == 4:
        sub = f"{slug_a}/{slug_b}" if rng.random() < 0.5 else slug_a
        ext = ".html" if rng.random() < 0.3 else ""
        return f"/{sec}/{sub}{ext}"
    q_choice = rng.randrange(3)
    if q_choice == 0:
        return f"/{sec}?q={slug_a}"
    if q_choice == 1:
        return f"/{sec}/{slug_a}?page={rng.randint(1, 25)}"
    return f"/{sec}/{slug_a}?lang=en&sort=asc"


def _read_txt_feed(path: Path, *, label: int, source: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        clean = line.strip()
        if clean and not clean.startswith("#"):
            records.append({"url": clean, "label": label, "source": source})
    return records


def _read_phishtank_csv(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return records
        lowered = {name.lower(): name for name in reader.fieldnames}
        url_col = lowered.get("url")
        if url_col is None:
            return records
        for row in reader:
            raw_url = (row.get(url_col) or "").strip()
            if raw_url:
                records.append({"url": raw_url, "label": 1, "source": "phishtank"})
    return records


def _read_top_domains_csv(path: Path, *, source: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        first_row = next(reader, None)
        if first_row is None:
            return records

        def _extract_domain(row_values: list[str]) -> str:
            if len(row_values) == 1:
                return row_values[0].strip()
            return row_values[1].strip()

        lowered_first = [cell.strip().lower() for cell in first_row]
        if "domain" not in lowered_first and "url" not in lowered_first:
            dom = _extract_domain(first_row)
            if dom:
                records.append({"url": f"https://{dom}", "label": 0, "source": source})

        for row in reader:
            if not row:
                continue
            dom = _extract_domain(row)
            if dom:
                records.append({"url": f"https://{dom}", "label": 0, "source": source})
    return records


def load_raw_records(raw_dir: Path, *, use_sample: bool = False) -> pd.DataFrame:
    """Load raw phishing and benign records from ``raw_dir`` into a single DataFrame."""
    if use_sample:
        sample_path = raw_dir / "sample_dataset.csv"
        if not sample_path.exists():
            raise FileNotFoundError(
                f"Sample dataset not found at '{sample_path}'. "
                "Run 'python -m ml_pipeline.download_data --mode sample' first."
            )
        df = pd.read_csv(sample_path)
        expected = {"url", "label", "source"}
        if not expected.issubset(df.columns):
            raise ValueError(f"Sample CSV must contain columns {sorted(expected)}.")
        return df[["url", "label", "source"]].copy()

    records: list[dict[str, Any]] = []
    phishtank_path = raw_dir / "phishtank.csv"
    if phishtank_path.exists():
        records.extend(_read_phishtank_csv(phishtank_path))

    openphish_path = raw_dir / "openphish.txt"
    if openphish_path.exists():
        records.extend(_read_txt_feed(openphish_path, label=1, source="openphish"))

    backup_phish_path = raw_dir / "phishing_database_backup.txt"
    if backup_phish_path.exists():
        records.extend(_read_txt_feed(backup_phish_path, label=1, source="phishing_database"))

    alexa_path = raw_dir / "alexa_top1m.csv"
    if alexa_path.exists():
        records.extend(_read_top_domains_csv(alexa_path, source="alexa_top1m"))

    tranco_path = raw_dir / "tranco_top1m.csv"
    if tranco_path.exists():
        records.extend(_read_top_domains_csv(tranco_path, source="tranco_top1m"))

    benign_csv = raw_dir / "benign_urls.csv"
    if benign_csv.exists():
        benign_df = pd.read_csv(benign_csv)
        if "url" in benign_df.columns:
            for raw_url in benign_df["url"].dropna().astype(str):
                records.append({"url": raw_url.strip(), "label": 0, "source": "benign_urls"})

    if not records:
        raise FileNotFoundError(
            f"No raw datasets found in '{raw_dir}'. "
            "Run 'python -m ml_pipeline.download_data' first."
        )

    df = pd.DataFrame.from_records(records)
    phish_count = int((df["label"] == 1).sum())
    benign_count = int((df["label"] == 0).sum())
    if phish_count == 0 or benign_count == 0:
        raise ValueError(
            "Both phishing and benign classes are required "
            f"(phishing={phish_count}, benign={benign_count})."
        )
    return df


def _has_non_root_path(normalized_url: str) -> bool:
    parsed = urlsplit(normalized_url)
    return bool((parsed.path and parsed.path != "/") or parsed.query)


def _enrich_benign_url_paths(
    df: pd.DataFrame,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Mitigate domain-only vs full-URL structural bias on benign top-site feeds."""
    benign_mask = df["label"] == 0
    phish_mask = df["label"] == 1

    benign_has_path_before = float(
        df.loc[benign_mask, "normalized_url"].map(_has_non_root_path).mean()
    )
    phish_has_path_before = float(
        df.loc[phish_mask, "normalized_url"].map(_has_non_root_path).mean()
    )
    benign_bare_ratio = 1.0 - benign_has_path_before

    if benign_bare_ratio <= 0.85:
        return df, {
            "applied": 0.0,
            "benign_has_path_before": benign_has_path_before,
            "benign_has_path_after": benign_has_path_before,
            "phishing_has_path": phish_has_path_before,
        }

    rng = random.Random(seed)
    updated_urls = df["normalized_url"].tolist()
    updated_raw = df["url"].tolist()

    for idx, is_benign in enumerate(benign_mask.tolist()):
        if not is_benign:
            continue
        current = updated_urls[idx]
        if _has_non_root_path(current):
            continue
        parsed = urlsplit(current)
        # Bare top-site domains lack scheme/path in raw CSV; balance scheme & diverse paths
        scheme = "http" if rng.random() < 0.25 else "https"
        host = parsed.netloc
        if rng.random() < 0.65:
            if not host.startswith("www.") and host.count(".") == 1 and rng.random() < 0.45:
                host = f"www.{host}"
            benign_path = _generate_diverse_benign_path(rng)
            enriched = f"{scheme}://{host}{benign_path}"
        else:
            enriched = f"{scheme}://{host}"
        updated_urls[idx] = normalize_url(enriched)
        updated_raw[idx] = enriched

    out = df.copy()
    out["url"] = updated_raw
    out["normalized_url"] = updated_urls
    benign_has_path_after = float(
        out.loc[benign_mask, "normalized_url"].map(_has_non_root_path).mean()
    )
    logger.info(
        "Benign path enrichment applied: benign_has_path %.3f -> %.3f (phishing=%.3f)",
        benign_has_path_before,
        benign_has_path_after,
        phish_has_path_before,
    )
    return out, {
        "applied": 1.0,
        "benign_has_path_before": benign_has_path_before,
        "benign_has_path_after": benign_has_path_after,
        "phishing_has_path": phish_has_path_before,
    }


def grouped_stratified_split(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset by ``registrable_domain`` so zero domains overlap across splits."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}.")

    domain_to_indices: dict[str, list[int]] = defaultdict(list)
    for row_idx, domain in enumerate(df["registrable_domain"].tolist()):
        domain_to_indices[str(domain)].append(row_idx)

    labels_list = df["label"].tolist()
    class_groups: dict[int, list[tuple[str, list[int]]]] = {0: [], 1: []}
    mixed_domains = 0
    for domain, indices in domain_to_indices.items():
        counts = Counter(int(labels_list[i]) for i in indices)
        majority_label = 1 if counts[1] >= counts[0] else 0
        if len(counts) > 1:
            mixed_domains += 1
        class_groups[majority_label].append((domain, indices))

    if mixed_domains > 0:
        logger.warning(
            "Found %d registrable domains containing both benign and phishing URLs; "
            "keeping each domain wholly in a single split to prevent leakage.",
            mixed_domains,
        )

    rng = random.Random(seed)
    target_ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    for cls_label in (0, 1):
        groups = class_groups[cls_label]
        rng.shuffle(groups)
        total_cls_rows = sum(len(idxs) for _, idxs in groups)
        desired = {name: total_cls_rows * ratio for name, ratio in target_ratios.items()}
        current = {"train": 0, "val": 0, "test": 0}

        for _, idxs in groups:
            best_split = max(
                ("train", "val", "test"),
                key=lambda name: (desired[name] - current[name]) / max(target_ratios[name], 1e-9),
            )
            split_indices[best_split].extend(idxs)
            current[best_split] += len(idxs)

    train_df = df.iloc[split_indices["train"]].sample(frac=1.0, random_state=seed).reset_index(
        drop=True
    )
    val_df = df.iloc[split_indices["val"]].sample(frac=1.0, random_state=seed).reset_index(
        drop=True
    )
    test_df = df.iloc[split_indices["test"]].sample(frac=1.0, random_state=seed).reset_index(
        drop=True
    )

    train_domains = set(train_df["registrable_domain"])
    val_domains = set(val_df["registrable_domain"])
    test_domains = set(test_df["registrable_domain"])

    if (train_domains & val_domains) or (train_domains & test_domains) or (
        val_domains & test_domains
    ):
        raise ValueError("Data leakage detected: registrable_domain overlap between splits!")

    return train_df, val_df, test_df


def _update_provenance_and_summary(
    *,
    provenance_path: Path,
    summary_path: Path,
    per_source_counts: dict[str, dict[str, int]],
    stats: dict[str, Any],
    use_sample: bool,
) -> None:
    """Merge preprocessing counts into provenance JSON and render dataset summary MD."""
    now_utc = datetime.now(timezone.utc).isoformat()
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    else:
        provenance = {
            "schema_version": "1.0",
            "mode": "sample" if use_sample else "real",
            "contains_synthetic_data": use_sample,
            "generated_at_utc": now_utc,
            "sources": [],
        }

    sources_list: list[dict[str, Any]] = list(provenance.get("sources", []))
    seen_names: set[str] = set()
    for entry in sources_list:
        name = str(entry.get("source_name", ""))
        seen_names.add(name)
        counts = per_source_counts.get(name)
        if counts is not None:
            entry["raw_count"] = counts["raw_count"]
            entry["dropped_invalid_count"] = counts["dropped_invalid_count"]
            entry["dropped_duplicate_count"] = counts["dropped_duplicate_count"]
            entry["dropped_conflicting_count"] = counts["dropped_conflicting_count"]
            entry["clean_count"] = counts["clean_count"]

    for name, counts in per_source_counts.items():
        if name not in seen_names:
            sources_list.append(
                {
                    "source_name": name,
                    "label": counts["label"],
                    "source_url": f"local_file:{name}",
                    "downloaded_at_utc": now_utc,
                    "local_file": str(name),
                    "raw_count": counts["raw_count"],
                    "dropped_invalid_count": counts["dropped_invalid_count"],
                    "dropped_duplicate_count": counts["dropped_duplicate_count"],
                    "dropped_conflicting_count": counts["dropped_conflicting_count"],
                    "clean_count": counts["clean_count"],
                }
            )

    provenance["processed_at_utc"] = now_utc
    provenance["sources"] = sources_list
    provenance["totals"] = {
        "raw_count": stats["raw_records"],
        "dropped_invalid_count": stats["invalid_dropped"],
        "dropped_duplicate_count": stats["exact_duplicates_removed"],
        "dropped_conflicting_count": stats["conflicting_dropped"],
        "downsampled_count": stats["downsampled_removed"],
        "clean_count": stats["total_clean_records"],
    }
    provenance["preprocessing"] = {
        "domain_leakage_free": stats["domain_leakage_free"],
        "path_bias_mitigation": stats["path_bias_mitigation"],
        "splits": stats["splits"],
    }

    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    # Render data/dataset_summary.md strictly from provenance + stats dictionaries
    lines: list[str] = [
        "# Tóm tắt Dữ liệu & Truy xuất Nguồn gốc (Data Provenance)",
        "",
        f"- **Chế độ dữ liệu (`mode`):** `{provenance.get('mode', 'unknown')}`",
        f"- **Chứa dữ liệu giả lập (`contains_synthetic_data`):** "
        f"`{provenance.get('contains_synthetic_data', False)}`",
        f"- **Thời gian tiền xử lý (UTC):** `{now_utc}`",
        f"- **Kiểm tra chống rò rỉ tên miền (`domain_leakage_free`):** "
        f"`{stats['domain_leakage_free']}` (0 domain giao nhau giữa Train / Val / Test)",
        "",
        "## 1. Bảng Truy xuất Nguồn gốc Dữ liệu (`data_provenance.json`)",
        "",
        "| Nguồn | Nhãn | URL Nguồn Tải | Thời gian tải (UTC) | Mẫu thô | Lỗi định dạng | "
        "Xung đột nhãn | Trùng lặp | Mẫu sạch cuối |",
        "| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for src in sources_list:
        label_str = "Phishing (1)" if src.get("label") == 1 else "Benign (0)"
        lines.append(
            f"| `{src.get('source_name', '')}` | {label_str} | "
            f"`{src.get('source_url', '')}` | `{src.get('downloaded_at_utc', '')}` | "
            f"{int(src.get('raw_count', 0)):,} | "
            f"{int(src.get('dropped_invalid_count', 0)):,} | "
            f"{int(src.get('dropped_conflicting_count', 0)):,} | "
            f"{int(src.get('dropped_duplicate_count', 0)):,} | "
            f"{int(src.get('clean_count', 0)):,} |"
        )

    totals = provenance["totals"]
    lines.extend(
        [
            f"| **Tổng cộng** | — | — | — | **{int(totals['raw_count']):,}** | "
            f"**{int(totals['dropped_invalid_count']):,}** | "
            f"**{int(totals['dropped_conflicting_count']):,}** | "
            f"**{int(totals['dropped_duplicate_count']):,}** | "
            f"**{int(totals['clean_count']):,}** |",
            "",
            "## 2. Phân bố Tập Huấn luyện / Kiểm định / Kiểm thử (Grouped Stratified 70/15/15)",
            "",
            "| Tập dữ liệu | Tổng mẫu | Phishing (1) | Benign (0) | Tỷ lệ Phishing | "
            "Unique eTLD+1 Domains |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for split_name in ("train", "val", "test"):
        sp = stats["splits"][split_name]
        rows = int(sp["rows"])
        phish = int(sp["phishing"])
        benign = int(sp["benign"])
        ratio = (phish / rows * 100.0) if rows > 0 else 0.0
        lines.append(
            f"| `{split_name}` | {rows:,} | {phish:,} | {benign:,} | "
            f"{ratio:.2f}% | {int(sp['unique_domains']):,} |"
        )

    bias = stats["path_bias_mitigation"]
    lines.extend(
        [
            "",
            "## 3. Xử lý Lệch Cấu trúc URL (Bare-Domain vs Full-URL Bias)",
            "",
            f"- **Áp dụng cân bằng path/scheme cho domain sạch:** "
            f"`{bool(bias.get('applied', 0.0))}`",
            f"- **Tỷ lệ URL Benign có path trước xử lý:** "
            f"`{bias['benign_has_path_before'] * 100:.2f}%`",
            f"- **Tỷ lệ URL Benign có path sau xử lý:** "
            f"`{bias['benign_has_path_after'] * 100:.2f}%`",
            f"- **Tỷ lệ URL Phishing có path:** `{bias['phishing_has_path'] * 100:.2f}%`",
            "",
        ]
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Generated dataset summary markdown at %s", summary_path)


def run_preprocessing(
    *,
    raw_dir: Path,
    processed_dir: Path,
    use_sample: bool = False,
    max_per_class: int | None = None,
    enrich_benign_paths: bool = True,
    seed: int = 42,
    provenance_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Normalize, deduplicate, split leak-free, and persist Parquet datasets & provenance."""
    defaults = PipelineConfig()
    if provenance_path is None:
        provenance_path = (
            defaults.provenance_path
            if raw_dir.resolve() == defaults.raw_dir.resolve()
            else raw_dir.parent / "data_provenance.json"
        )
    if summary_path is None:
        summary_path = (
            defaults.dataset_summary_path
            if raw_dir.resolve() == defaults.raw_dir.resolve()
            else raw_dir.parent / "dataset_summary.md"
        )

    raw_df = load_raw_records(raw_dir, use_sample=use_sample)
    logger.info("Loaded %d raw records.", len(raw_df))

    per_source_counts: dict[str, dict[str, int]] = {}

    def _ensure_source(src_name: str, lbl: int) -> dict[str, int]:
        if src_name not in per_source_counts:
            per_source_counts[src_name] = {
                "label": lbl,
                "raw_count": 0,
                "dropped_invalid_count": 0,
                "dropped_duplicate_count": 0,
                "dropped_conflicting_count": 0,
                "clean_count": 0,
            }
        return per_source_counts[src_name]

    clean_rows: list[dict[str, Any]] = []
    invalid_count = 0
    for row in raw_df.itertuples(index=False):
        raw_url = str(row.url)
        label = int(row.label)
        source = str(row.source)
        src_bucket = _ensure_source(source, label)
        src_bucket["raw_count"] += 1
        try:
            normalized = normalize_url(raw_url)
            domain = extract_registrable_domain(normalized)
        except InvalidURLError:
            invalid_count += 1
            src_bucket["dropped_invalid_count"] += 1
            continue
        clean_rows.append(
            {
                "url": raw_url,
                "normalized_url": normalized,
                "label": label,
                "source": source,
                "registrable_domain": domain,
            }
        )

    if not clean_rows:
        raise ValueError("All raw URLs failed validation during preprocessing.")

    df = pd.DataFrame(clean_rows)

    # Remove URLs that appear with conflicting labels across sources
    label_nunique = df.groupby("normalized_url")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    conflicting_count = int(conflict_mask.sum())
    if conflicting_count > 0:
        for src in df.loc[conflict_mask, "source"].tolist():
            per_source_counts[str(src)]["dropped_conflicting_count"] += 1
        logger.warning("Dropping %d records with conflicting labels.", conflicting_count)
        df = df[~conflict_mask].copy()

    dup_mask = df.duplicated(subset=["normalized_url"], keep="first")
    dedup_removed = int(dup_mask.sum())
    if dedup_removed > 0:
        for src in df.loc[dup_mask, "source"].tolist():
            per_source_counts[str(src)]["dropped_duplicate_count"] += 1
        df = df[~dup_mask].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if enrich_benign_paths:
        df, path_stats = _enrich_benign_url_paths(df, seed=seed)
        post_dup_mask = df.duplicated(subset=["normalized_url"], keep="first")
        post_dups = int(post_dup_mask.sum())
        if post_dups > 0:
            for src in df.loc[post_dup_mask, "source"].tolist():
                per_source_counts[str(src)]["dropped_duplicate_count"] += 1
            dedup_removed += post_dups
            df = df[~post_dup_mask].reset_index(drop=True)
    else:
        benign_has_path = float(
            df.loc[df["label"] == 0, "normalized_url"].map(_has_non_root_path).mean()
        )
        phish_has_path = float(
            df.loc[df["label"] == 1, "normalized_url"].map(_has_non_root_path).mean()
        )
        path_stats = {
            "applied": 0.0,
            "benign_has_path_before": benign_has_path,
            "benign_has_path_after": benign_has_path,
            "phishing_has_path": phish_has_path,
        }

    before_downsample = len(df)
    if max_per_class is not None and max_per_class > 0:
        parts: list[pd.DataFrame] = []
        for cls_val in (0, 1):
            cls_df = df[df["label"] == cls_val]
            if len(cls_df) > max_per_class:
                cls_df = cls_df.sample(n=max_per_class, random_state=seed)
            parts.append(cls_df)
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(
            drop=True
        )
    downsampled_removed = before_downsample - len(df)

    for src, count in df["source"].value_counts().items():
        per_source_counts[str(src)]["clean_count"] = int(count)

    cfg = PipelineConfig()
    train_df, val_df, test_df = grouped_stratified_split(
        df,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        test_ratio=cfg.split.test_ratio,
        seed=seed,
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    def _split_summary(split_df: pd.DataFrame) -> dict[str, Any]:
        return {
            "rows": int(len(split_df)),
            "phishing": int((split_df["label"] == 1).sum()),
            "benign": int((split_df["label"] == 0).sum()),
            "unique_domains": int(split_df["registrable_domain"].nunique()),
        }

    stats: dict[str, Any] = {
        "raw_records": int(len(raw_df)),
        "invalid_dropped": invalid_count,
        "conflicting_dropped": conflicting_count,
        "exact_duplicates_removed": dedup_removed,
        "downsampled_removed": downsampled_removed,
        "total_clean_records": int(len(df)),
        "domain_leakage_free": True,
        "path_bias_mitigation": path_stats,
        "splits": {
            "train": _split_summary(train_df),
            "val": _split_summary(val_df),
            "test": _split_summary(test_df),
        },
    }
    stats_path = processed_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    _update_provenance_and_summary(
        provenance_path=provenance_path,
        summary_path=summary_path,
        per_source_counts=per_source_counts,
        stats=stats,
        use_sample=use_sample,
    )
    logger.info("Saved processed Parquet splits and stats to %s", processed_dir)
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset preprocessing."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, and group-split URL datasets without domain leakage."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=defaults.raw_dir,
        help="Input directory containing raw feeds (default: data/raw).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=defaults.processed_dir,
        help="Output directory for processed Parquet files (default: data/processed).",
    )
    parser.add_argument(
        "--provenance-path",
        type=Path,
        default=defaults.provenance_path,
        help="Path to data_provenance.json.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=defaults.dataset_summary_path,
        help="Path to auto-generated dataset_summary.md.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Read data/raw/sample_dataset.csv instead of full raw feeds.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on records per class after cleaning.",
    )
    parser.add_argument(
        "--enrich-benign-paths",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mitigate bare-domain vs full-URL structural bias in benign feeds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.split.random_seed,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for dataset preprocessing."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    stats = run_preprocessing(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        use_sample=args.use_sample,
        max_per_class=args.max_per_class,
        enrich_benign_paths=args.enrich_benign_paths,
        seed=args.seed,
        provenance_path=args.provenance_path,
        summary_path=args.summary_path,
    )
    logger.info("Preprocessing complete: %s", json.dumps(stats["splits"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
