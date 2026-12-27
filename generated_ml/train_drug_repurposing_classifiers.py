"""Auto-generated classical ML training script for PrimeKG drug repurposing."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.automatic_feature_engineering import prepare_primekg_features
from src.automatic_ml_trainer import train_classical_models
from src.training_logger import TrainingLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-generated PrimeKG ML Classifier Trainer")
    parser.add_argument("--data-dir", type=Path, default=Path('DATA'))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger = TrainingLogger()
    prepared = prepare_primekg_features(
        data_dir=args.data_dir,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        logger=logger,
    )
    results = train_classical_models(prepared=prepared, models_dir=args.models_dir, seed=args.seed, logger=logger)
    print(f"Trained {len(results['models'])} classical models. Best: {results['best_model_name']}")


if __name__ == "__main__":
    main()
