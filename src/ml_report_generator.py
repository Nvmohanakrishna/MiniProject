"""Structured training summary and report generator (results/training_summary.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.dataset_analyzer import SUITABILITY_GRAPH, SUITABILITY_ML
from src.training_logger import TrainingLogger


def generate_training_report(
    inventory: Dict[str, Any],
    suitability: Dict[str, Any],
    preprocessing: Dict[str, Any],
    codegen: Dict[str, Any],
    evaluation: Dict[str, Any],
    logger: TrainingLogger,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble and persist results/training_summary.json and print final report."""
    proj = Path(inventory["project_root"])
    counts = suitability["counts_by_category"]

    summary_header = {
        "total_datasets_discovered": inventory["total_csv_files"],
        "total_datasets_processed": len(preprocessing["datasets"]),
        "total_datasets_suitable_ml": counts.get(SUITABILITY_ML, 0) + (1 if suitability["has_primekg_core"] else 0),
        "total_datasets_graph": counts.get(SUITABILITY_GRAPH, 0),
        "total_models_trained": len(evaluation["models"]),
        "best_model_name": evaluation["best_model_name"],
        "best_model_metrics": evaluation["best_model_metrics"],
        "best_model_ranking": evaluation["best_model_ranking"],
    }

    # Log the final banner first so logger.timings gets populated with end timestamp & total duration
    logger.log_final_report(summary_header)

    full_report = {
        "project": "Intelligent Drug Repurposing using Knowledge Graphs, Graph Neural Networks, and Explainable Artificial Intelligence",
        "summary": summary_header,
        "timings": logger.timings,
        "dataset_root": inventory["dataset_root"],
        "total_size_gb_decimal": inventory["total_size_gb_decimal"],
        "total_size_gb_binary": inventory["total_size_gb_binary"],
        "suitability_counts": counts,
        "datasets": suitability["datasets"],
        "preprocessing": preprocessing["datasets"],
        "generated_ml": codegen["generated_files"],
        "dataset_splits": evaluation["dataset_splits"],
        "model_comparison": evaluation["comparison_table"],
        "rgcn_epoch_history": evaluation["rgcn_epoch_history"],
        "log_file": "logs/training_history.log",
    }

    out = output_path or (proj / "results" / "training_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    return full_report
