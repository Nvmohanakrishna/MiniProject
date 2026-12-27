"""Automatic ML code and configuration generator saving scripts to generated_ml/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


CLASSIFIERS_TEMPLATE = '''"""Auto-generated classical ML training script for PrimeKG drug repurposing."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.automatic_feature_engineering import prepare_primekg_features
from src.automatic_ml_trainer import train_classical_models
from src.training_logger import TrainingLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-generated PrimeKG ML Classifier Trainer")
    parser.add_argument("--data-dir", type=Path, default=Path({data_root!r}))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--neg-ratio", type=int, default={neg_ratio})
    parser.add_argument("--seed", type=int, default={seed})
    args = parser.parse_args()

    logger = TrainingLogger()
    prepared = prepare_primekg_features(
        data_dir=args.data_dir,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        logger=logger,
    )
    results = train_classical_models(prepared=prepared, models_dir=args.models_dir, seed=args.seed, logger=logger)
    print(f"Trained {{len(results['models'])}} classical models. Best: {{results['best_model_name']}}")


if __name__ == "__main__":
    main()
'''


RGCN_TEMPLATE = '''"""Auto-generated PyTorch R-GCN training script for PrimeKG link prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.automatic_feature_engineering import prepare_primekg_features
from src.rgcn_model import train_rgcn_link_predictor
from src.training_logger import TrainingLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-generated PrimeKG R-GCN Trainer")
    parser.add_argument("--data-dir", type=Path, default=Path({data_root!r}))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default={rgcn_epochs})
    parser.add_argument("--seed", type=int, default={seed})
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
'''


STANDALONE_TEMPLATE = '''"""Auto-generated supervised ML script for standalone CSV: {filename}."""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.automatic_feature_engineering import prepare_tabular_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=Path, default=Path({csv_rel_path!r}))
    parser.add_argument("--target", type=str, default={target_col!r})
    args = parser.parse_args()

    data = prepare_tabular_features(args.csv_path, args.target)
    models = {{
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=150, random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=150, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
        "MLPClassifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
    }}
    for name, clf in models.items():
        pipe = Pipeline([("prep", data["preprocessor"]), ("clf", clf)])
        pipe.fit(data["X_train"], data["y_train"])
        preds = pipe.predict(data["X_test"])
        print(f"{{name:22s}} | Acc={{accuracy_score(data['y_test'], preds):.4f}} | F1={{f1_score(data['y_test'], preds, average='weighted'):.4f}}")


if __name__ == "__main__":
    main()
'''


def generate_ml_artifacts(
    inventory: Dict[str, Any],
    suitability: Dict[str, Any],
    output_dir: Optional[Path] = None,
    rgcn_epochs: int = 20,
    neg_ratio: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate reusable ML configuration and executable Python scripts in generated_ml/."""
    proj = Path(inventory["project_root"])
    gen_dir = output_dir or (proj / "generated_ml")
    gen_dir.mkdir(parents=True, exist_ok=True)

    data_root = inventory["dataset_root"]
    generated_files: List[str] = []

    config = {
        "project": "Intelligent Drug Repurposing",
        "dataset_root": data_root,
        "has_primekg_core": suitability["has_primekg_core"],
        "combined_ml_task": suitability["combined_ml_task"],
        "models": [
            "LogisticRegression",
            "RandomForest",
            "ExtraTrees",
            "HistGradientBoosting",
            "MLPClassifier",
            "R-GCN",
        ],
        "split_strategy": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": seed},
        "neg_ratio": neg_ratio,
        "rgcn_epochs": rgcn_epochs,
        "standalone_supervised_datasets": suitability.get("standalone_supervised_datasets", []),
    }
    cfg_path = gen_dir / "pipeline_config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    generated_files.append(cfg_path.relative_to(proj).as_posix())

    if suitability["has_primekg_core"]:
        clf_script = gen_dir / "train_drug_repurposing_classifiers.py"
        clf_script.write_text(
            CLASSIFIERS_TEMPLATE.format(data_root=data_root, neg_ratio=neg_ratio, seed=seed),
            encoding="utf-8",
        )
        generated_files.append(clf_script.relative_to(proj).as_posix())

        rgcn_script = gen_dir / "train_rgcn_link_predictor.py"
        rgcn_script.write_text(
            RGCN_TEMPLATE.format(data_root=data_root, rgcn_epochs=rgcn_epochs, seed=seed),
            encoding="utf-8",
        )
        generated_files.append(rgcn_script.relative_to(proj).as_posix())

    # Generate standalone supervised scripts for any newly added standalone CSVs
    inv_by_rel = {d["relative_path"]: d for d in inventory["datasets"]}
    for rel in suitability.get("standalone_supervised_datasets", []):
        meta = inv_by_rel[rel]
        target = meta["candidate_target_columns"][0]
        stem = Path(meta["filename"]).stem
        st_path = gen_dir / f"train_standalone_{stem}.py"
        st_path.write_text(
            STANDALONE_TEMPLATE.format(
                filename=meta["filename"],
                csv_rel_path=rel,
                target_col=target,
            ),
            encoding="utf-8",
        )
        generated_files.append(st_path.relative_to(proj).as_posix())

    return {
        "generated_dir": gen_dir.relative_to(proj).as_posix(),
        "config_path": cfg_path.relative_to(proj).as_posix(),
        "generated_files": generated_files,
        "config": config,
    }
