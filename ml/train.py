"""End-to-end ML training and evaluation pipeline for Intelligent Drug Repurposing."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import (
    FEATURE_NAMES,
    TrainIndicationIndex,
    build_feature_matrix,
)
from ml.kg_data import KnowledgeGraphStore, load_knowledge_graph


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def sample_negative_pairs(
    kg: KnowledgeGraphStore,
    positive_pairs: Sequence[Tuple[int, int]],
    neg_ratio: int = 1,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Sample realistic negative (drug, disease) pairs from active drugs and diseases."""
    rng = np.random.default_rng(seed)

    forbidden: Set[Tuple[int, int]] = set(kg.indication_pairs) | set(kg.off_label_pairs)
    active_drugs = sorted({d for d, _ in positive_pairs})
    active_diseases = sorted({dis for _, dis in positive_pairs})

    target_count = len(positive_pairs) * neg_ratio
    negatives: Set[Tuple[int, int]] = set()

    # Include up to 20% hard negatives from known contraindications among active nodes
    active_drug_set = set(active_drugs)
    active_disease_set = set(active_diseases)
    hard_candidates = [
        (d, dis)
        for d, dis in sorted(kg.contraindication_pairs)
        if d in active_drug_set and dis in active_disease_set and (d, dis) not in forbidden
    ]
    if hard_candidates:
        hard_limit = min(len(hard_candidates), target_count // 5)
        chosen_idx = rng.choice(len(hard_candidates), size=hard_limit, replace=False)
        for idx in chosen_idx:
            negatives.add(hard_candidates[int(idx)])

    # Fill remaining negatives from active drug x active disease pool
    while len(negatives) < target_count:
        batch_size = max(1024, (target_count - len(negatives)) * 2)
        d_samples = rng.choice(active_drugs, size=batch_size, replace=True)
        dis_samples = rng.choice(active_diseases, size=batch_size, replace=True)
        for d, dis in zip(d_samples.tolist(), dis_samples.tolist()):
            pair = (int(d), int(dis))
            if pair not in forbidden and pair not in negatives:
                negatives.add(pair)
                if len(negatives) >= target_count:
                    break

    return sorted(negatives)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute classification and ranking metrics from predicted probabilities."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> List[dict]:
    """Reduce curve arrays cleanly for frontend charting."""
    if len(x) <= max_points:
        idx = np.arange(len(x))
    else:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def _evidence_level(prob: float, shared_prots: int, shared_paths: int, ppi_2hop: int) -> str:
    if prob >= 0.80 and (shared_prots > 0 or shared_paths > 0):
        return "High"
    if prob >= 0.65 or ppi_2hop >= 3:
        return "Medium"
    return "Exploratory"


def train_and_evaluate(
    data_dir: Path,
    artifacts_dir: Path,
    neg_ratio: int = 1,
    seed: int = 42,
) -> dict:
    """Run full PrimeKG ML training, evaluation, and artifact export."""
    t0 = time.perf_counter()
    print(f"[1/6] Loading PrimeKG dataset from {data_dir} ...")
    kg = load_knowledge_graph(data_dir)
    positive_pairs = sorted(kg.indication_pairs)
    print(
        f"      Loaded {len(kg.nodes_df):,} nodes | "
        f"{len(positive_pairs):,} unique drug-disease indication pairs."
    )

    print(f"[2/6] Sampling negative pairs (neg_ratio={neg_ratio}) and splitting 70/15/15 ...")
    negative_pairs = sample_negative_pairs(kg, positive_pairs, neg_ratio=neg_ratio, seed=seed)

    all_pairs = positive_pairs + negative_pairs
    all_labels = np.array([1] * len(positive_pairs) + [0] * len(negative_pairs), dtype=int)

    pairs_train, pairs_tmp, y_train, y_tmp = train_test_split(
        all_pairs,
        all_labels,
        test_size=0.30,
        random_state=seed,
        stratify=all_labels,
    )
    pairs_val, pairs_test, y_val, y_test = train_test_split(
        pairs_tmp,
        y_tmp,
        test_size=0.50,
        random_state=seed,
        stratify=y_tmp,
    )

    train_pos_pairs = [pair for pair, lbl in zip(pairs_train, y_train) if lbl == 1]
    train_idx = TrainIndicationIndex.from_pairs(train_pos_pairs)

    print("[3/6] Engineering leakage-free Knowledge Graph & biological features ...")
    X_train = build_feature_matrix(kg, train_idx, pairs_train)
    X_val = build_feature_matrix(kg, train_idx, pairs_val)
    X_test = build_feature_matrix(kg, train_idx, pairs_test)

    print("[4/6] Training and comparing 3 ML models on validation set ...")
    candidates = {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=16,
                        min_samples_leaf=3,
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=45,
            min_samples_leaf=20,
            random_state=seed,
        ),
    }

    model_comparison: Dict[str, dict] = {}
    best_name = ""
    best_val_auc = -1.0
    best_model = None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]
        val_metrics = evaluate_predictions(y_val, val_prob)
        test_metrics = evaluate_predictions(y_test, test_prob)
        model_comparison[name] = {
            "validation": val_metrics,
            "test": test_metrics,
        }
        print(
            f"      - {name:20s} | Val ROC-AUC: {val_metrics['roc_auc']:.4f} | "
            f"Test Acc: {test_metrics['accuracy']:.4f} | Test F1: {test_metrics['f1_score']:.4f}"
        )
        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            best_name = name
            best_model = model

    assert best_model is not None

    print(f"[5/6] Evaluating selected best model ({best_name}) and computing curves/XAI ...")
    best_test_prob = best_model.predict_proba(X_test)[:, 1]
    best_test_metrics = evaluate_predictions(y_test, best_test_prob)

    fpr, tpr, _ = roc_curve(y_test, best_test_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, best_test_prob)

    # Permutation importance on test set for genuine model-agnostic explanations
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=seed,
        scoring="roc_auc",
        n_jobs=-1,
    )
    feat_importances = sorted(
        [
            {
                "feature": feat,
                "importance": round(float(imp), 5),
                "std": round(float(std), 5),
            }
            for feat, imp, std in zip(FEATURE_NAMES, perm.importances_mean, perm.importances_std)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    # Build top ranked predictions from held-out test set + novel candidate screening
    ranked_test = sorted(
        zip(pairs_test, y_test.tolist(), best_test_prob.tolist(), range(len(pairs_test))),
        key=lambda row: row[2],
        reverse=True,
    )
    top_predictions = []
    for rank, ((d_idx, dis_idx), true_lbl, prob, row_i) in enumerate(ranked_test[:25], start=1):
        d_prots = kg.drug_proteins.get(d_idx, set())
        dis_prots = kg.disease_proteins.get(dis_idx, set())
        shared_prots = sorted(d_prots & dis_prots)
        shared_paths = sorted(
            kg.drug_pathways.get(d_idx, set()) & kg.disease_pathways.get(dis_idx, set())
        )
        target_prot_names = [kg.node_name.get(p, str(p)) for p in (shared_prots or sorted(d_prots))[:4]]
        pathway_names = [
            kg.node_name.get(pw, str(pw))
            for pw in (shared_paths or sorted(kg.drug_pathways.get(d_idx, set())))[:2]
        ]
        ppi_2hop = int(X_test.iloc[row_i]["ppi_2hop_paths"])
        top_predictions.append(
            {
                "rank": rank,
                "drug_index": int(d_idx),
                "drug_name": kg.node_name.get(d_idx, str(d_idx)),
                "disease_index": int(dis_idx),
                "disease_name": kg.node_name.get(dis_idx, str(dis_idx)),
                "probability": round(float(prob), 4),
                "ground_truth_label": int(true_lbl),
                "evidence_level": _evidence_level(
                    prob, len(shared_prots), len(shared_paths), ppi_2hop
                ),
                "target_proteins": target_prot_names if target_prot_names else ["Unavailable in KG"],
                "biological_pathways": pathway_names if pathway_names else ["Unavailable in KG"],
            }
        )

    print(f"[6/6] Saving model and evaluation artifacts to {artifacts_dir} ...")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_names": FEATURE_NAMES,
            "train_positive_pairs": train_pos_pairs,
            "neg_ratio": neg_ratio,
            "seed": seed,
        },
        artifacts_dir / "model.joblib",
        compress=3,
    )

    metrics_payload = {
        "best_model": best_name,
        "dataset": {
            "total_nodes": int(len(kg.nodes_df)),
            "total_drugs": int(len(kg.drug_indices)),
            "total_diseases": int(len(kg.disease_indices)),
            "positive_indication_pairs": int(len(positive_pairs)),
            "negative_sampled_pairs": int(len(negative_pairs)),
            "train_size": int(len(pairs_train)),
            "val_size": int(len(pairs_val)),
            "test_size": int(len(pairs_test)),
        },
        "test_metrics": best_test_metrics,
        "model_comparison": model_comparison,
        "training_seconds": round(time.perf_counter() - t0, 2),
        "research_disclaimer": (
            "Predictions are computational research outputs generated from PrimeKG "
            "and are not confirmed medical diagnoses or treatment recommendations."
        ),
    }

    curves_payload = {
        "best_model": best_name,
        "roc_curve": _downsample_curve(fpr, tpr),
        "pr_curve": _downsample_curve(rec_curve, prec_curve),
        "feature_importances": feat_importances,
    }

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(artifacts_dir / "curves.json", "w", encoding="utf-8") as f:
        json.dump(curves_payload, f, indent=2)

    with open(artifacts_dir / "top_predictions.json", "w", encoding="utf-8") as f:
        json.dump(top_predictions, f, indent=2)

    print("Training complete!")
    print(json.dumps(best_test_metrics, indent=2))
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PrimeKG drug repurposing ML model.")
    parser.add_argument("--data-dir", type=Path, default=Path("DATA"))
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
