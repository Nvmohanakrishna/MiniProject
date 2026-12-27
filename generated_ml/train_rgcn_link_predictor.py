"""Auto-generated PyTorch R-GCN training script for PrimeKG link prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.automatic_feature_engineering import prepare_primekg_features
from src.rgcn_model import train_rgcn_link_predictor
from src.training_logger import TrainingLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-generated PrimeKG R-GCN Trainer")
    parser.add_argument("--data-dir", type=Path, default=Path('DATA'))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger = TrainingLogger()
    prepared = prepare_primekg_features(data_dir=args.data_dir, neg_ratio=1, seed=args.seed, logger=logger)
    res = train_rgcn_link_predictor(
        prepared=prepared,
        models_dir=args.models_dir,
        epochs=args.epochs,
        seed=args.seed,
        logger=logger,
    )
    print("R-GCN test metrics:", res["test_metrics"])


if __name__ == "__main__":
    main()
