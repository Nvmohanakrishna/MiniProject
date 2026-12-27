"""Automatic recursive CSV dataset discovery with chunked inspection."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.training_logger import TrainingLogger


EXCLUDED_DIRS: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "artifacts",
    "cleaned_data",
    "results",
    "models",
    "logs",
    "generated_ml",
    "node_modules",
    "web",
}

TARGET_KEYWORDS = (
    "label",
    "target",
    "class",
    "y",
    "outcome",
    "status",
    "indication",
    "relation",
    "is_",
    "has_",
)

KEY_COLUMNS = {
    "node_index",
    "node_id",
    "x_index",
    "y_index",
    "x_id",
    "y_id",
    "mondo_id",
    "drug_id",
    "disease_id",
    "protein_id",
    "gene_id",
    "group_id_bert",
}


@dataclass
class DatasetProfile:
    filename: str
    relative_path: str
    absolute_path: str
    size_bytes: int
    size_mb: float
    size_gb: float
    encoding: str
    delimiter: str
    row_count: int
    column_count: int
    columns: List[str]
    dtypes: Dict[str, str]
    missing_values: Dict[str, int]
    total_missing: int
    duplicate_rows: int
    candidate_target_columns: List[str]
    feature_columns: List[str]
    join_keys: List[str]
    sample_values: Dict[str, List[str]] = field(default_factory=dict)
    inspection_duration_sec: float = 0.0


def find_project_root(start_path: Optional[Path] = None) -> Path:
    """Identify the project root automatically by walking upward from cwd/module."""
    candidates = [
        (start_path or Path.cwd()).resolve(),
        Path(__file__).resolve().parent.parent,
    ]
    markers = {"DATA", "data", "ml", "src", "requirements.txt", "app.py"}
    for base in candidates:
        for parent in [base, *base.parents]:
            if any((parent / m).exists() for m in markers):
                return parent
    return Path(__file__).resolve().parent.parent


def find_dataset_root(project_root: Path) -> Path:
    """Locate the dataset root directory recursively inside project_root."""
    preferred = [
        project_root / "data" / "dataverse_files",
        project_root / "DATA",
        project_root / "data",
    ]
    for path in preferred:
        if path.exists() and path.is_dir() and any(path.rglob("*.csv")):
            return path

    # Fallback: find the directory with the largest number of CSVs
    dir_counts: Dict[Path, int] = {}
    for csv_file in project_root.rglob("*.csv"):
        if any(part in EXCLUDED_DIRS for part in csv_file.relative_to(project_root).parts):
            continue
        dir_counts[csv_file.parent] = dir_counts.get(csv_file.parent, 0) + 1

    if not dir_counts:
        raise FileNotFoundError(f"No CSV datasets found under {project_root}")

    best_dir = max(dir_counts.items(), key=lambda item: item[1])[0]
    return best_dir


def detect_encoding_and_delimiter(csv_path: Path) -> Tuple[str, str]:
    """Safely detect text encoding and CSV delimiter from a small sample."""
    raw = csv_path.read_bytes()[:65536]
    encoding = "utf-8"
    text = ""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if not text:
        text = raw.decode("latin-1", errors="replace")
        encoding = "latin-1"

    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=[",", "\t", ";", "|"])
        delimiter = dialect.delimiter
    except csv.Error:
        first_line = text.splitlines()[0] if text.splitlines() else ""
        counts = {d: first_line.count(d) for d in (",", "\t", ";", "|")}
        best_d = max(counts.items(), key=lambda kv: kv[1])
        if best_d[1] > 0:
            delimiter = best_d[0]
    return encoding, delimiter


def inspect_csv_chunked(
    csv_path: Path,
    project_root: Path,
    chunk_size: int = 100_000,
) -> DatasetProfile:
    """Inspect a CSV file safely via chunked pandas reads without exhausting RAM."""
    t0 = time.perf_counter()
    size_bytes = csv_path.stat().st_size
    encoding, delimiter = detect_encoding_and_delimiter(csv_path)

    row_count = 0
    columns: List[str] = []
    dtypes: Dict[str, str] = {}
    missing_counts: Dict[str, int] = {}
    seen_hashes: Set[int] = set()
    duplicate_rows = 0
    sample_values: Dict[str, List[str]] = {}

    # Sample first 200 rows for lightweight dtype & sample value inspection
    preview = pd.read_csv(
        csv_path,
        nrows=200,
        encoding=encoding,
        sep=delimiter,
        low_memory=False,
    )
    columns = [str(c) for c in preview.columns]
    dtypes = {str(col): str(dt) for col, dt in preview.dtypes.items()}
    missing_counts = {c: 0 for c in columns}
    for col in columns:
        vals = preview[col].dropna().astype(str).head(4).tolist()
        sample_values[col] = [v[:100] for v in vals]

    reader = pd.read_csv(
        csv_path,
        chunksize=chunk_size,
        encoding=encoding,
        sep=delimiter,
        low_memory=False,
    )
    for chunk in reader:
        row_count += len(chunk)
        na_series = chunk.isna().sum()
        for col in columns:
            missing_counts[col] += int(na_series.get(col, 0))

        # Memory-safe duplicate detection via 64-bit row hashes
        hashes = pd.util.hash_pandas_object(chunk, index=False).tolist()
        for h in hashes:
            if h in seen_hashes:
                duplicate_rows += 1
            else:
                seen_hashes.add(h)

    candidate_targets = [
        c
        for c in columns
        if any(kw in c.lower() for kw in TARGET_KEYWORDS)
    ]
    join_keys = [c for c in columns if c.lower() in KEY_COLUMNS]
    feature_columns = [
        c for c in columns if c not in candidate_targets and c not in join_keys
    ]

    rel_path = csv_path.relative_to(project_root).as_posix()
    duration = round(time.perf_counter() - t0, 2)
    return DatasetProfile(
        filename=csv_path.name,
        relative_path=rel_path,
        absolute_path=str(csv_path),
        size_bytes=size_bytes,
        size_mb=round(size_bytes / (1024 * 1024), 2),
        size_gb=round(size_bytes / (1024 * 1024 * 1024), 4),
        encoding=encoding,
        delimiter=delimiter,
        row_count=row_count,
        column_count=len(columns),
        columns=columns,
        dtypes=dtypes,
        missing_values=missing_counts,
        total_missing=sum(missing_counts.values()),
        duplicate_rows=duplicate_rows,
        candidate_target_columns=candidate_targets,
        feature_columns=feature_columns,
        join_keys=join_keys,
        sample_values=sample_values,
        inspection_duration_sec=duration,
    )


def infer_file_relationships(profiles: List[DatasetProfile]) -> List[Dict[str, Any]]:
    """Detect join/foreign-key relationships across discovered CSV files."""
    relationships: List[Dict[str, Any]] = []
    for i, p1 in enumerate(profiles):
        cols1 = set(p1.columns)
        for p2 in profiles[i + 1 :]:
            cols2 = set(p2.columns)
            shared_keys = sorted((cols1 & cols2) & KEY_COLUMNS)
            # Also detect edges.x_index / y_index -> nodes.node_index
            cross_links: List[str] = []
            if {"x_index", "y_index"}.issubset(cols1) and "node_index" in cols2:
                cross_links.append("x_index/y_index -> node_index")
            if {"x_index", "y_index"}.issubset(cols2) and "node_index" in cols1:
                cross_links.append("node_index <- x_index/y_index")
            if {"x_id", "y_id"}.issubset(cols1) and "node_id" in cols2:
                cross_links.append("x_id/y_id -> node_id")
            if {"x_id", "y_id"}.issubset(cols2) and "node_id" in cols1:
                cross_links.append("node_id <- x_id/y_id")

            if shared_keys or cross_links:
                relationships.append(
                    {
                        "source_file": p1.relative_path,
                        "target_file": p2.relative_path,
                        "shared_keys": shared_keys,
                        "cross_links": cross_links,
                    }
                )
    return relationships


def discover_datasets(
    project_root: Optional[Path] = None,
    dataset_root: Optional[Path] = None,
    logger: Optional[TrainingLogger] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan dataset_root recursively, inspect every CSV, and save inventory JSON."""
    t0 = time.perf_counter()
    proj = find_project_root(project_root)
    ds_root = Path(dataset_root) if dataset_root else find_dataset_root(proj)

    csv_files = sorted(
        [
            p
            for p in ds_root.rglob("*.csv")
            if not any(part in EXCLUDED_DIRS for part in p.relative_to(proj).parts)
        ],
        key=lambda p: p.name.lower(),
    )

    total_bytes = sum(p.stat().st_size for p in csv_files)
    total_gb_decimal = round(total_bytes / 1e9, 3)
    total_gb_binary = round(total_bytes / (1024**3), 3)

    if logger is not None:
        logger.log_session_start(
            project_title="Intelligent Drug Repurposing",
            dataset_root=ds_root.relative_to(proj).as_posix() + "/",
            total_csv_files=len(csv_files),
            total_size_gb=total_gb_decimal,
        )

    profiles: List[DatasetProfile] = []
    total_files = len(csv_files)
    for idx, csv_path in enumerate(csv_files, start=1):
        if logger is not None:
            logger.log(f"Dataset {idx}/{total_files}: {csv_path.name}")
            logger.log("Dataset inspection started.")
        profile = inspect_csv_chunked(csv_path, proj)
        profiles.append(profile)
        if logger is not None:
            logger.timings["dataset_inspection_durations_sec"][csv_path.name] = (
                profile.inspection_duration_sec
            )
            logger.log("Dataset inspection completed.")
            logger.log(f"Rows: {profile.row_count}")
            logger.log(f"Columns: {profile.column_count}")

    relationships = infer_file_relationships(profiles)
    discovery_dur = round(time.perf_counter() - t0, 2)
    if logger is not None:
        logger.timings["discovery_duration_sec"] = discovery_dur

    inventory = {
        "project_root": str(proj),
        "dataset_root": ds_root.relative_to(proj).as_posix(),
        "total_csv_files": len(profiles),
        "total_size_bytes": total_bytes,
        "total_size_gb_decimal": total_gb_decimal,
        "total_size_gb_binary": total_gb_binary,
        "discovery_duration_sec": discovery_dur,
        "datasets": [asdict(p) for p in profiles],
        "relationships": relationships,
    }

    out = output_path or (proj / "results" / "dataset_inventory.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return inventory


if __name__ == "__main__":
    log = TrainingLogger()
    inv = discover_datasets(logger=log)
    print(f"Saved inventory for {inv['total_csv_files']} CSV files.")
