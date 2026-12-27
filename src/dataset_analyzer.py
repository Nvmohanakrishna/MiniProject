"""Automatic CSV dataset suitability & biological domain classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


SUITABILITY_ML = "Suitable for supervised ML"
SUITABILITY_GRAPH = "Suitable for graph construction"
SUITABILITY_FEATURES = "Suitable for feature engineering"
SUITABILITY_SUPPORT = "Supporting or reference data"
SUITABILITY_REDUNDANT = "Duplicate or redundant dataset"
SUITABILITY_NOT_ML = "Not directly suitable for ML training"


def _detect_domains(profile: Dict[str, Any]) -> List[str]:
    name = profile["filename"].lower()
    cols = {c.lower() for c in profile["columns"]}
    samples_blob = " ".join(
        " ".join(v) for v in profile.get("sample_values", {}).values()
    ).lower()

    domains: List[str] = []
    if (
        "drug" in name
        or "molecular_weight" in cols
        or "atc_1" in cols
        or "drugbank" in samples_blob
    ):
        domains.append("Drug information")
    if (
        "disease" in name
        or "mondo_id" in cols
        or "mayo_symptoms" in cols
        or "mondo" in samples_blob
    ):
        domains.append("Disease information")
    if "gene/protein" in samples_blob or "ncbi" in samples_blob or "protein" in samples_blob:
        domains.append("Gene/Protein information")
    if {"relation", "x_index", "y_index"}.issubset(cols) or {"relation", "x_id", "y_id"}.issubset(cols):
        domains.append("Drug-disease & drug-target graph relationships")
    if "pathway" in cols or "reactome" in samples_blob:
        domains.append("Biological pathway information")
    if any(c in cols for c in ("tpsa", "clogp", "pharmacodynamics", "mechanism_of_action")):
        domains.append("Physicochemical & pharmacological features")
    if not domains:
        domains.append("General biological / supporting metadata")
    return domains


def analyze_dataset_suitability(
    inventory: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Classify each discovered CSV independently without blind per-file training."""
    datasets = inventory["datasets"]
    filenames_present = {d["filename"].lower() for d in datasets}
    has_core_graph = {"nodes.csv", "edges.csv"}.issubset(filenames_present)

    analyzed: List[Dict[str, Any]] = []
    ml_task_datasets: List[str] = []
    graph_datasets: List[str] = []
    feature_datasets: List[str] = []
    redundant_datasets: List[str] = []
    standalone_ml_datasets: List[str] = []

    for profile in datasets:
        fname = profile["filename"].lower()
        cols = {c.lower() for c in profile["columns"]}
        domains = _detect_domains(profile)

        if fname in {"kg.csv", "kg_raw.csv", "kg_giant.csv", "kg_grouped.csv"} and has_core_graph:
            category = SUITABILITY_REDUNDANT
            role = "redundant_kg_export"
            reason = (
                "Full Knowledge Graph variant duplicated by nodes.csv + edges.csv; "
                "skipped from loading to avoid redundant RAM usage and duplicate edges."
            )
            redundant_datasets.append(profile["relative_path"])
        elif fname == "edges.csv" or ({"relation", "x_index", "y_index"}.issubset(cols)):
            category = SUITABILITY_GRAPH
            role = "graph_edges_and_labels"
            reason = (
                "Contains multi-relational graph triples (drug-disease indications, "
                "drug-protein targets, PPI, pathways). Combined with nodes.csv to construct "
                "Knowledge Graph and supervised drug-disease link prediction samples."
            )
            graph_datasets.append(profile["relative_path"])
            ml_task_datasets.append(profile["relative_path"])
        elif fname == "nodes.csv" or ({"node_index", "node_type", "node_name"}.issubset(cols)):
            category = SUITABILITY_GRAPH
            role = "graph_nodes"
            reason = (
                "Defines canonical entity indices and types (drug, disease, gene/protein, pathway); "
                "used for Knowledge Graph construction and leakage-free identifier mapping."
            )
            graph_datasets.append(profile["relative_path"])
        elif "drug_features" in fname or {"molecular_weight", "tpsa", "clogp"}.issubset(cols):
            category = SUITABILITY_FEATURES
            role = "drug_features"
            reason = (
                "Provides drug physicochemical and descriptive attributes keyed by node_index; "
                "joined onto drug-disease pairs during feature engineering."
            )
            feature_datasets.append(profile["relative_path"])
        elif "disease_features" in fname or "mondo_definition" in cols:
            category = SUITABILITY_FEATURES
            role = "disease_features"
            reason = (
                "Provides MONDO/Orphanet/Mayo disease metadata keyed by node_index; "
                "aggregated per node_index for disease context without label leakage."
            )
            feature_datasets.append(profile["relative_path"])
        elif "grouped_diseases" in fname or "bert_map" in fname:
            category = SUITABILITY_SUPPORT
            role = "supporting_mapping"
            reason = "Supporting disease ontology / BERT grouping reference table."
        else:
            # Check if a user added a new standalone tabular dataset with a clear target column
            targets = profile.get("candidate_target_columns", [])
            if targets and profile["row_count"] >= 30 and profile["column_count"] >= 3:
                category = SUITABILITY_ML
                role = "standalone_supervised_csv"
                reason = (
                    f"Standalone tabular dataset with candidate target column(s) {targets}; "
                    "eligible for automatic supervised ML classification pipeline."
                )
                ml_task_datasets.append(profile["relative_path"])
                standalone_ml_datasets.append(profile["relative_path"])
            else:
                category = SUITABILITY_NOT_ML
                role = "unclassified_supporting"
                reason = (
                    "No valid classification target or graph schema detected; "
                    "excluded from direct supervised model training."
                )

        analyzed.append(
            {
                "filename": profile["filename"],
                "relative_path": profile["relative_path"],
                "size_mb": profile["size_mb"],
                "rows": profile["row_count"],
                "columns": profile["column_count"],
                "domains": domains,
                "suitability_category": category,
                "pipeline_role": role,
                "reason": reason,
                "missing_values_total": profile["total_missing"],
                "duplicate_rows": profile["duplicate_rows"],
            }
        )

    report = {
        "dataset_root": inventory["dataset_root"],
        "total_datasets_discovered": len(analyzed),
        "has_primekg_core": has_core_graph,
        "counts_by_category": {
            SUITABILITY_ML: sum(1 for a in analyzed if a["suitability_category"] == SUITABILITY_ML),
            SUITABILITY_GRAPH: sum(1 for a in analyzed if a["suitability_category"] == SUITABILITY_GRAPH),
            SUITABILITY_FEATURES: sum(1 for a in analyzed if a["suitability_category"] == SUITABILITY_FEATURES),
            SUITABILITY_SUPPORT: sum(1 for a in analyzed if a["suitability_category"] == SUITABILITY_SUPPORT),
            SUITABILITY_REDUNDANT: sum(1 for a in analyzed if a["suitability_category"] == SUITABILITY_REDUNDANT),
            SUITABILITY_NOT_ML: sum(1 for a in analyzed if a["suitability_category"] == SUITABILITY_NOT_ML),
        },
        "combined_ml_task": (
            "PrimeKG Drug-Disease Link Prediction (nodes.csv + edges.csv + drug_features.csv + disease_features.csv)"
            if has_core_graph
            else "Standalone Supervised Tabular ML"
        ),
        "standalone_supervised_datasets": standalone_ml_datasets,
        "graph_construction_datasets": graph_datasets,
        "feature_engineering_datasets": feature_datasets,
        "redundant_datasets": redundant_datasets,
        "datasets": analyzed,
    }

    proj = Path(inventory["project_root"])
    out = output_path or (proj / "results" / "dataset_suitability_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
