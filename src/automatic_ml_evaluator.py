"""Model evaluation, ranking metrics (MRR, Hits@K), and comparison outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.features import FEATURE_NAMES, TrainIndicationIndex, build_feature_matrix
from src.automatic_feature_engineering import PreparedPrimeKGData
from src.rgcn_model import predict_rgcn_probabilities
from src.training_logger import TrainingLogger


def _classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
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


def _compute_ranking_metrics(
    prepared: PreparedPrimeKGData,
    classical_models: Dict[str, Any],
    rgcn_bundle: Optional[Dict[str, Any]],
    max_queries: int = 200,
    num_negatives: int = 99,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Compute filtered drug-disease MRR and Hits@1/10/50 on held-out test positives."""
    rng = np.random.default_rng(seed)
    test_pos = [p for p, y in zip(prepared.pairs_test, prepared.y_test) if y == 1]
    if not test_pos:
        return {}

    query_pairs = test_pos[: min(max_queries, len(test_pos))]
    active_diseases = sorted({dis for _, dis in prepared.kg.indication_pairs})
    known_forbidden: Set[Tuple[int, int]] = (
        set(prepared.kg.indication_pairs) | set(prepared.kg.off_label_pairs)
    )

    candidate_pairs: List[Tuple[int, int]] = []
    query_slices: List[Tuple[int, int]] = []  # (start, end), index 0 inside slice is the true positive

    for drug_idx, true_dis in query_pairs:
        start = len(candidate_pairs)
        candidate_pairs.append((drug_idx, true_dis))
        negs_added = 0
        sampled_dis = rng.choice(active_diseases, size=min(len(active_diseases), num_negatives * 3), replace=False)
        for cand_dis in sampled_dis.tolist():
            if cand_dis != true_dis and (drug_idx, cand_dis) not in known_forbidden:
                candidate_pairs.append((drug_idx, int(cand_dis)))
                negs_added += 1
                if negs_added >= num_negatives:
                    break
        query_slices.append((start, len(candidate_pairs)))

    train_idx = TrainIndicationIndex.from_pairs(prepared.train_positive_pairs)
    X_rank = build_feature_matrix(prepared.kg, train_idx, candidate_pairs)

    all_scores: Dict[str, np.ndarray] = {}
    for name, model in classical_models.items():
        all_scores[name] = model.predict_proba(X_rank)[:, 1]

    if rgcn_bundle is not None:
        all_scores["R-GCN"] = predict_rgcn_probabilities(
            rgcn_bundle["model"],
            rgcn_bundle["adj_by_rel"],
            rgcn_bundle["global_to_local"],
            candidate_pairs,
        )

    ranking_by_model: Dict[str, Dict[str, Any]] = {}
    for name, scores in all_scores.items():
        ranks: List[int] = []
        for s_idx, e_idx in query_slices:
            slice_scores = scores[s_idx:e_idx]
            true_score = slice_scores[0]
            # Pessimistic tie handling: count strictly greater + half of ties? Standard optimistic/exact: 1 + count(> true)
            rank = 1 + int(np.sum(slice_scores[1:] > true_score))
            ranks.append(rank)
        ranks_arr = np.array(ranks, dtype=np.float64)
        ranking_by_model[name] = {
            "mrr": round(float(np.mean(1.0 / ranks_arr)), 4),
            "hits_at_1": round(float(np.mean(ranks_arr <= 1)), 4),
            "hits_at_10": round(float(np.mean(ranks_arr <= 10)), 4),
            "hits_at_50": round(float(np.mean(ranks_arr <= 50)), 4),
            "queries_evaluated": len(query_slices),
            "candidates_per_query": num_negatives + 1,
        }
    return ranking_by_model


def _save_comparison_plot(
    rows: List[Dict[str, Any]],
    rgcn_epochs: List[Dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2 if rgcn_epochs else 1, figsize=(14 if rgcn_epochs else 8, 5.2))
    if not rgcn_epochs:
        ax_bar = axes
    else:
        ax_bar, ax_ep = axes

    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    w = 0.2

    acc = [r["test_accuracy"] * 100 for r in rows]
    f1 = [r["test_f1_score"] * 100 for r in rows]
    roc = [r["test_roc_auc"] * 100 for r in rows]
    pr = [r["test_pr_auc"] * 100 for r in rows]

    ax_bar.bar(x - 1.5 * w, acc, w, label="Accuracy", color="#2563eb")
    ax_bar.bar(x - 0.5 * w, f1, w, label="F1-Score", color="#16a34a")
    ax_bar.bar(x + 0.5 * w, roc, w, label="ROC-AUC", color="#0284c7")
    ax_bar.bar(x + 1.5 * w, pr, w, label="PR-AUC", color="#9333ea")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax_bar.set_ylabel("Score (%)")
    ax_bar.set_ylim(0, 108)
    ax_bar.set_title("Automatic ML & R-GCN Model Comparison (Held-Out Test Set)")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="lower right", fontsize=8)

    if rgcn_epochs:
        eps = [e["epoch"] for e in rgcn_epochs]
        val_roc = [e["val_roc_auc"] * 100 for e in rgcn_epochs]
        val_pr = [e["val_pr_auc"] * 100 for e in rgcn_epochs]
        ax_ep.plot(eps, val_roc, marker="o", label="Validation ROC-AUC (%)", color="#1d63dc")
        ax_ep.plot(eps, val_pr, marker="s", label="Validation PR-AUC (%)", color="#16a34a")
        ax_ep.set_xlabel("Epoch")
        ax_ep.set_ylabel("Validation AUC (%)")
        ax_ep.set_title("R-GCN Epoch-Wise Validation Performance")
        ax_ep.grid(True, linestyle="--", alpha=0.35)
        ax_ep.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def evaluate_all_models(
    prepared: PreparedPrimeKGData,
    training_output: Dict[str, Any],
    results_dir: Path,
    seed: int = 42,
    logger: Optional[TrainingLogger] = None,
) -> Dict[str, Any]:
    """Evaluate all trained models on classification + ranking metrics and save comparison files."""
    t0 = time.perf_counter()
    if logger is not None:
        logger.log("Comprehensive model evaluation (classification + ranking MRR/Hits@K) started.")

    results_dir.mkdir(parents=True, exist_ok=True)

    ranking_metrics = _compute_ranking_metrics(
        prepared=prepared,
        classical_models=training_output["classical_models"],
        rgcn_bundle=training_output.get("rgcn_bundle"),
        seed=seed,
    )

    comparison_rows: List[Dict[str, Any]] = []
    detailed_models: Dict[str, Any] = {}

    best_model_name = ""
    best_val_roc = -1.0

    for name, test_prob in training_output["test_probs"].items():
        val_prob = training_output["val_probs"][name]
        val_m = _classification_metrics(prepared.y_val, val_prob)
        test_m = _classification_metrics(prepared.y_test, test_prob)
        rk = ranking_metrics.get(name, {})
        dur = training_output["durations_sec"].get(name, 0.0)

        detailed_models[name] = {
            "training_duration_sec": dur,
            "validation": val_m,
            "test": test_m,
            "ranking": rk,
        }
        comparison_rows.append(
            {
                "model": name,
                "training_duration_sec": dur,
                "val_accuracy": val_m["accuracy"],
                "val_roc_auc": val_m["roc_auc"],
                "val_pr_auc": val_m["pr_auc"],
                "test_accuracy": test_m["accuracy"],
                "test_precision": test_m["precision"],
                "test_recall": test_m["recall"],
                "test_f1_score": test_m["f1_score"],
                "test_roc_auc": test_m["roc_auc"],
                "test_pr_auc": test_m["pr_auc"],
                "mrr": rk.get("mrr"),
                "hits_at_1": rk.get("hits_at_1"),
                "hits_at_10": rk.get("hits_at_10"),
                "hits_at_50": rk.get("hits_at_50"),
            }
        )

        if val_m["roc_auc"] > best_val_roc:
            best_val_roc = val_m["roc_auc"]
            best_model_name = name

    comparison_rows.sort(key=lambda r: r["test_roc_auc"], reverse=True)

    csv_path = results_dir / "automatic_ml_comparison.csv"
    json_path = results_dir / "automatic_ml_comparison.json"
    png_path = results_dir / "automatic_ml_comparison.png"

    pd.DataFrame(comparison_rows).to_csv(csv_path, index=False)

    payload = {
        "best_model_name": best_model_name,
        "best_model_metrics": detailed_models[best_model_name]["test"],
        "best_model_ranking": detailed_models[best_model_name]["ranking"],
        "dataset_splits": {
            "train_samples": int(len(prepared.X_train)),
            "val_samples": int(len(prepared.X_val)),
            "test_samples": int(len(prepared.X_test)),
            "num_features": int(len(prepared.feature_names)),
        },
        "models": detailed_models,
        "comparison_table": comparison_rows,
        "rgcn_epoch_history": training_output.get("rgcn_epoch_history", []),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _save_comparison_plot(
        comparison_rows,
        training_output.get("rgcn_epoch_history", []),
        png_path,
    )

    eval_dur = round(time.perf_counter() - t0, 2)
    if logger is not None:
        logger.timings["evaluation_duration_sec"] = eval_dur
        logger.log(
            f"Evaluation completed in {eval_dur:.2f} seconds. Best model: {best_model_name} "
            f"(Test Acc={detailed_models[best_model_name]['test']['accuracy']:.4f}, "
            f"ROC-AUC={detailed_models[best_model_name]['test']['roc_auc']:.4f})."
        )

    return payload
