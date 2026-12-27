"""Main automatic ML discovery, code generation, training, and reporting entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from src.automatic_dataset_discovery import discover_datasets, find_project_root
from src.automatic_feature_engineering import prepare_primekg_features
from src.automatic_ml_evaluator import evaluate_all_models
from src.automatic_ml_generator import generate_ml_artifacts
from src.automatic_ml_trainer import train_all_models
from src.automatic_preprocessing import preprocess_discovered_datasets
from src.dataset_analyzer import analyze_dataset_suitability
from src.ml_report_generator import generate_training_report
from src.training_logger import TrainingLogger


def run_pipeline(
    data_dir: Optional[Path] = None,
    rgcn_epochs: int = 20,
    neg_ratio: int = 1,
    seed: int = 42,
    force: bool = False,
    skip_rgcn: bool = False,
) -> dict:
    project_root = find_project_root()
    logger = TrainingLogger(log_path=project_root / "logs" / "training_history.log")

    # 1-3. Discover datasets & generate inventory
    inventory = discover_datasets(
        project_root=project_root,
        dataset_root=data_dir,
        logger=logger,
    )

    # 4. Suitability analysis
    suitability = analyze_dataset_suitability(inventory=inventory)
    logger.log(
        f"Suitability analysis complete: {suitability['combined_ml_task']} "
        f"(ML={suitability['counts_by_category'].get('Suitable for supervised ML', 0)}, "
        f"Graph={suitability['counts_by_category'].get('Suitable for graph construction', 0)}, "
        f"Features={suitability['counts_by_category'].get('Suitable for feature engineering', 0)}, "
        f"Redundant={suitability['counts_by_category'].get('Duplicate or redundant dataset', 0)})."
    )

    # 5. Generate reusable ML scripts & config
    codegen = generate_ml_artifacts(
        inventory=inventory,
        suitability=suitability,
        rgcn_epochs=rgcn_epochs,
        neg_ratio=neg_ratio,
        seed=seed,
    )
    logger.log(f"Generated {len(codegen['generated_files'])} reusable ML artifacts in {codegen['generated_dir']}/.")

    # 6. Preprocess discovered datasets
    preprocessing = preprocess_discovered_datasets(
        inventory=inventory,
        suitability=suitability,
        logger=logger,
    )

    if not suitability["has_primekg_core"]:
        raise RuntimeError(
            "PrimeKG core files (nodes.csv + edges.csv) were not found in the discovered dataset directory."
        )

    # 7. Feature engineering & leakage-free split
    resolved_data_dir = project_root / inventory["dataset_root"]
    prepared = prepare_primekg_features(
        data_dir=resolved_data_dir,
        neg_ratio=neg_ratio,
        seed=seed,
        logger=logger,
    )

    # 8-9. Train/resume all classical ML models + R-GCN
    training_output = train_all_models(
        prepared=prepared,
        inventory=inventory,
        models_dir=project_root / "models",
        rgcn_epochs=rgcn_epochs,
        neg_ratio=neg_ratio,
        seed=seed,
        force=force,
        run_rgcn=not skip_rgcn,
        logger=logger,
    )

    # 10-11. Evaluate all models (Classification + Ranking MRR/Hits@K) & save comparisons
    evaluation = evaluate_all_models(
        prepared=prepared,
        training_output=training_output,
        results_dir=project_root / "results",
        seed=seed,
        logger=logger,
    )

    # 12-13. Generate final training summary & print IST report
    report = generate_training_report(
        inventory=inventory,
        suitability=suitability,
        preprocessing=preprocessing,
        codegen=codegen,
        evaluation=evaluation,
        logger=logger,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automatic CSV Discovery, ML Generation, R-GCN Training, and IST Reporting."
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional explicit dataset directory.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of R-GCN training epochs.")
    parser.add_argument("--neg-ratio", type=int, default=1, help="Negative sampling ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force full retraining even if matching checkpoints exist.",
    )
    parser.add_argument(
        "--skip-rgcn",
        action="store_true",
        help="Skip R-GCN training and run classical ML models only.",
    )
    args = parser.parse_args()

    run_pipeline(
        data_dir=args.data_dir,
        rgcn_epochs=args.epochs,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        force=args.force,
        skip_rgcn=args.skip_rgcn,
    )


if __name__ == "__main__":
    main()
