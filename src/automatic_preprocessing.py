"""Automatic dataset preprocessing for PrimeKG and any newly discovered CSVs."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.dataset_analyzer import SUITABILITY_ML, SUITABILITY_REDUNDANT
from src.training_logger import TrainingLogger


_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*\.?\s*$")


def _extract_numeric(val: object) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        match = _NUM_RE.search(text)
        return float(match.group(1)) if match else float("nan")


def _count_iqr_outliers(series: pd.Series) -> int:
    clean = series.dropna()
    if len(clean) < 10:
        return 0
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return 0
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return int(((clean < low) | (clean > high)).sum())


def preprocess_discovered_datasets(
    inventory: Dict[str, Any],
    suitability: Dict[str, Any],
    logger: Optional[TrainingLogger] = None,
    cleaned_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Clean and preprocess suitable CSV datasets without leaking test data."""
    proj = Path(inventory["project_root"])
    out_dir = cleaned_dir or (proj / "cleaned_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    inv_by_rel = {d["relative_path"]: d for d in inventory["datasets"]}
    valid_node_indices: Optional[set] = None

    # Ensure nodes.csv is processed before edges.csv if both exist
    ordered = sorted(
        suitability["datasets"],
        key=lambda item: (
            0 if item["pipeline_role"] == "graph_nodes" else 1,
            item["filename"].lower(),
        ),
    )

    processed_records: List[Dict[str, Any]] = []
    for item in ordered:
        rel_path = item["relative_path"]
        fname = item["filename"]
        role = item["pipeline_role"]
        cat = item["suitability_category"]
        src_path = proj / rel_path
        meta = inv_by_rel[rel_path]

        t0 = time.perf_counter()
        if logger is not None:
            logger.log(f"Preprocessing started for {fname} ({cat}).")

        summary_entry: Dict[str, Any] = {
            "filename": fname,
            "relative_path": rel_path,
            "pipeline_role": role,
            "suitability_category": cat,
            "cleaned_output": None,
            "outliers_detected": {},
            "notes": "",
        }

        if role == "graph_nodes":
            df = pd.read_csv(src_path, encoding=meta["encoding"], sep=meta["delimiter"])
            before = len(df)
            df = df.drop_duplicates(subset=["node_index"], keep="first").copy()
            for col in ("node_type", "node_name", "node_source"):
                if col in df.columns:
                    df[col] = df[col].fillna("unknown").astype(str).str.strip()
            valid_node_indices = set(df["node_index"].tolist())
            cleaned_path = out_dir / "nodes_cleaned.csv"
            df.to_csv(cleaned_path, index=False)
            summary_entry["cleaned_output"] = cleaned_path.relative_to(proj).as_posix()
            summary_entry["notes"] = (
                f"Used for graph construction (retained {len(df):,}/{before:,} canonical nodes)."
            )

        elif role == "graph_edges_and_labels":
            # Stream edges.csv in chunks to filter invalid references & extract unique drug-disease pairs
            node_type_map: Dict[int, str] = {}
            nodes_clean_path = out_dir / "nodes_cleaned.csv"
            if nodes_clean_path.exists():
                ndf = pd.read_csv(nodes_clean_path, usecols=["node_index", "node_type"])
                node_type_map = dict(zip(ndf["node_index"], ndf["node_type"]))
                valid_node_indices = set(node_type_map.keys())

            indication_pairs = set()
            total_edges = 0
            invalid_edges = 0
            for chunk in pd.read_csv(
                src_path,
                chunksize=250_000,
                encoding=meta["encoding"],
                sep=meta["delimiter"],
                usecols=["relation", "x_index", "y_index"],
            ):
                total_edges += len(chunk)
                if valid_node_indices is not None:
                    mask_valid = chunk["x_index"].isin(valid_node_indices) & chunk["y_index"].isin(
                        valid_node_indices
                    )
                    invalid_edges += int((~mask_valid).sum())
                    chunk = chunk[mask_valid]

                ind_sub = chunk[chunk["relation"] == "indication"]
                for x, y in zip(ind_sub["x_index"].tolist(), ind_sub["y_index"].tolist()):
                    if node_type_map.get(x) == "drug" and node_type_map.get(y) == "disease":
                        indication_pairs.add((int(x), int(y)))

            pairs_df = pd.DataFrame(
                sorted(indication_pairs), columns=["drug_index", "disease_index"]
            )
            cleaned_path = out_dir / "indication_pairs_cleaned.csv"
            pairs_df.to_csv(cleaned_path, index=False)
            summary_entry["cleaned_output"] = cleaned_path.relative_to(proj).as_posix()
            summary_entry["notes"] = (
                f"Used for graph construction & link-prediction labels; checked {total_edges:,} edges "
                f"({invalid_edges} invalid), extracted {len(pairs_df):,} unique (drug, disease) indication pairs."
            )

        elif role == "drug_features":
            df = pd.read_csv(src_path, encoding=meta["encoding"], sep=meta["delimiter"])
            df = df.drop_duplicates(subset=["node_index"], keep="first").copy()
            for num_col in ("molecular_weight", "tpsa", "clogp"):
                if num_col in df.columns:
                    df[f"{num_col}_num"] = df[num_col].apply(_extract_numeric)
                    summary_entry["outliers_detected"][num_col] = _count_iqr_outliers(
                        df[f"{num_col}_num"]
                    )
            if "category" in df.columns:
                df["category_clean"] = df["category"].fillna("Unavailable in dataset").astype(str)
            # Exclude 'indication' free-text column from ML features to prevent target leakage
            cleaned_path = out_dir / "drug_features_cleaned.csv"
            keep_cols = [
                c
                for c in (
                    "node_index",
                    "category_clean",
                    "group",
                    "state",
                    "molecular_weight_num",
                    "tpsa_num",
                    "clogp_num",
                )
                if c in df.columns
            ]
            df[keep_cols].to_csv(cleaned_path, index=False)
            summary_entry["cleaned_output"] = cleaned_path.relative_to(proj).as_posix()
            summary_entry["notes"] = (
                f"Used for feature engineering ({len(df):,} drugs; parsed numeric MW/TPSA/cLogP; "
                "removed leakage-prone free-text indication column from ML matrix)."
            )

        elif role == "disease_features":
            df = pd.read_csv(
                src_path,
                encoding=meta["encoding"],
                sep=meta["delimiter"],
                usecols=["node_index", "mondo_id", "mondo_name", "mondo_definition", "mayo_symptoms"],
            )
            agg_df = df.groupby("node_index", sort=False, as_index=False).first()
            agg_df["has_mondo_def"] = agg_df["mondo_definition"].notna().astype(int)
            agg_df["has_mayo_symptoms"] = agg_df["mayo_symptoms"].notna().astype(int)
            cleaned_path = out_dir / "disease_features_cleaned.csv"
            agg_df.to_csv(cleaned_path, index=False)
            summary_entry["cleaned_output"] = cleaned_path.relative_to(proj).as_posix()
            summary_entry["notes"] = (
                f"Used for feature engineering & metadata display (aggregated {len(df):,} rows into "
                f"{len(agg_df):,} unique disease node_index entries)."
            )

        elif cat == SUITABILITY_REDUNDANT:
            summary_entry["notes"] = (
                "Duplicate/redundant full-graph export; skipped preprocessing (covered by nodes.csv + edges.csv)."
            )

        elif role == "standalone_supervised_csv":
            df = pd.read_csv(src_path, encoding=meta["encoding"], sep=meta["delimiter"])
            before = len(df)
            df = df.drop_duplicates().copy()
            # Drop obvious ID/leakage columns
            drop_cols = [c for c in df.columns if c.lower().endswith("_id") or c.lower() == "id"]
            if drop_cols:
                df = df.drop(columns=drop_cols)
            cleaned_path = out_dir / f"{src_path.stem}_cleaned.csv"
            df.to_csv(cleaned_path, index=False)
            summary_entry["cleaned_output"] = cleaned_path.relative_to(proj).as_posix()
            summary_entry["notes"] = (
                f"Cleaned standalone supervised dataset ({len(df):,}/{before:,} rows retained; "
                "imputation/scaling deferred until after train/test split to prevent leakage)."
            )

        else:
            summary_entry["notes"] = (
                "Supporting reference table; retained for lookup only (no ML model trained on this file)."
            )

        dur = round(time.perf_counter() - t0, 2)
        summary_entry["processing_duration_sec"] = dur
        processed_records.append(summary_entry)

        if logger is not None:
            logger.timings["dataset_preprocessing_durations_sec"][fname] = dur
            logger.log(f"Preprocessing completed for {fname}.")
            logger.log(f"Processing duration: {dur:.2f} seconds.")
            logger.log(f"Dataset role: {summary_entry['notes']}")

    return {
        "cleaned_dir": out_dir.relative_to(proj).as_posix(),
        "datasets": processed_records,
    }
