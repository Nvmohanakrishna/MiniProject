"""Automatic ML model training orchestrator with checkpointing & IST logging."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.automatic_feature_engineering import PreparedPrimeKGData
from src.rgcn_model import (
    load_rgcn_checkpoint,
    predict_rgcn_probabilities,
    train_rgcn_link_predictor,
)
from src.training_logger import TrainingLogger


def _quick_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def _build_classical_candidates(seed: int) -> Dict[str, Any]:
    return {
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
        "ExtraTrees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=250,
                        max_depth=18,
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
        "MLPClassifier": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(96, 48),
                        max_iter=120,
                        early_stopping=True,
                        n_iter_no_change=10,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def compute_config_fingerprint(
    inventory: Dict[str, Any],
    seed: int,
    neg_ratio: int,
    rgcn_epochs: int,
) -> str:
    payload = {
        "files": [
            (d["relative_path"], d["size_bytes"], d["row_count"])
            for d in inventory["datasets"]
        ],
        "seed": seed,
        "neg_ratio": neg_ratio,
        "rgcn_epochs": rgcn_epochs,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def train_classical_models(
    prepared: PreparedPrimeKGData,
    models_dir: Path,
    seed: int = 42,
    logger: Optional[TrainingLogger] = None,
    force: bool = True,
    fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Train or resume all 5 scikit-learn models on the same PrimeKG split."""
    models_dir.mkdir(parents=True, exist_ok=True)
    candidates = _build_classical_candidates(seed)
    manifest_path = models_dir / "checkpoint_manifest.json"
    manifest: Dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )

    trained_models: Dict[str, Any] = {}
    val_probs_by_model: Dict[str, np.ndarray] = {}
    test_probs_by_model: Dict[str, np.ndarray] = {}
    durations_sec: Dict[str, float] = {}
    best_name = ""
    best_val_auc = -1.0

    dataset_label = "PrimeKG Combined Drug-Disease Link Prediction"
    n_train = len(prepared.X_train)
    n_val = len(prepared.X_val)
    n_test = len(prepared.X_test)
    n_feats = len(prepared.feature_names)

    for name, estimator in candidates.items():
        ckpt_file = models_dir / f"{name.lower()}.joblib"
        can_resume = (
            not force
            and ckpt_file.exists()
            and fingerprint is not None
            and manifest.get("fingerprint") == fingerprint
            and name in manifest.get("classical_models", {})
        )

        if can_resume:
            t0 = time.perf_counter()
            if logger is not None:
                logger.log(f"{name} valid checkpoint found — resuming from {ckpt_file.name}.")
            bundle = joblib.load(ckpt_file)
            model = bundle["model"]
            dur = float(manifest["classical_models"][name].get("training_duration_sec", 0.0))
        else:
            t0 = time.perf_counter()
            if logger is not None:
                logger.log(f"{name} training started.")
            model = estimator
            model.fit(prepared.X_train, prepared.y_train)
            dur = round(time.perf_counter() - t0, 2)
            joblib.dump(
                {
                    "model": model,
                    "model_name": name,
                    "feature_names": prepared.feature_names,
                    "train_positive_pairs": prepared.train_positive_pairs,
                    "seed": seed,
                },
                ckpt_file,
                compress=3,
            )
            if logger is not None:
                logger.log(f"{name} training completed.")
                logger.raw(f"Training duration: {dur:.2f} seconds")

        val_prob = model.predict_proba(prepared.X_val)[:, 1]
        test_prob = model.predict_proba(prepared.X_test)[:, 1]
        val_m = _quick_metrics(prepared.y_val, val_prob)
        test_m = _quick_metrics(prepared.y_test, test_prob)

        if logger is not None:
            logger.timings["model_training_durations_sec"][name] = dur
            logger.raw(
                f"Dataset: {dataset_label} | Train: {n_train} | Val: {n_val} | Test: {n_test} | Features: {n_feats}"
            )
            logger.raw(
                f"Validation -> Acc: {val_m['accuracy']:.4f}, F1: {val_m['f1_score']:.4f}, "
                f"ROC-AUC: {val_m['roc_auc']:.4f}, PR-AUC: {val_m['pr_auc']:.4f}"
            )
            logger.raw(
                f"Test       -> Acc: {test_m['accuracy']:.4f}, F1: {test_m['f1_score']:.4f}, "
                f"ROC-AUC: {test_m['roc_auc']:.4f}, PR-AUC: {test_m['pr_auc']:.4f}"
            )

        trained_models[name] = model
        val_probs_by_model[name] = val_prob
        test_probs_by_model[name] = test_prob
        durations_sec[name] = dur

        if val_m["roc_auc"] > best_val_auc:
            best_val_auc = val_m["roc_auc"]
            best_name = name

    # Save best classical model bundle
    best_ckpt = models_dir / "best_classical_model.joblib"
    joblib.dump(
        {
            "model": trained_models[best_name],
            "model_name": best_name,
            "feature_names": prepared.feature_names,
            "train_positive_pairs": prepared.train_positive_pairs,
            "seed": seed,
        },
        best_ckpt,
        compress=3,
    )

    return {
        "models": trained_models,
        "val_probs": val_probs_by_model,
        "test_probs": test_probs_by_model,
        "durations_sec": durations_sec,
        "best_model_name": best_name,
        "best_ckpt": str(best_ckpt),
    }


def train_all_models(
    prepared: PreparedPrimeKGData,
    inventory: Dict[str, Any],
    models_dir: Path,
    rgcn_epochs: int = 20,
    neg_ratio: int = 1,
    seed: int = 42,
    force: bool = False,
    run_rgcn: bool = True,
    logger: Optional[TrainingLogger] = None,
) -> Dict[str, Any]:
    """Train/resume all 5 classical models + R-GCN and update checkpoint manifest."""
    fingerprint = compute_config_fingerprint(inventory, seed=seed, neg_ratio=neg_ratio, rgcn_epochs=rgcn_epochs)
    manifest_path = models_dir / "checkpoint_manifest.json"
    manifest: Dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )

    classical_res = train_classical_models(
        prepared=prepared,
        models_dir=models_dir,
        seed=seed,
        logger=logger,
        force=force,
        fingerprint=fingerprint,
    )

    all_val_probs = dict(classical_res["val_probs"])
    all_test_probs = dict(classical_res["test_probs"])
    all_durations = dict(classical_res["durations_sec"])
    rgcn_epoch_history = []
    rgcn_bundle = None

    if run_rgcn:
        rgcn_ckpt = models_dir / "rgcn_model.pt"
        can_resume_rgcn = (
            not force
            and rgcn_ckpt.exists()
            and manifest.get("fingerprint") == fingerprint
            and manifest.get("rgcn", {}).get("epochs") == rgcn_epochs
        )
        if can_resume_rgcn:
            if logger is not None:
                logger.log(f"R-GCN valid checkpoint found — resuming from {rgcn_ckpt.name}.")
            rgcn_model, g2l, adj, rgcn_epoch_history = load_rgcn_checkpoint(rgcn_ckpt)
            val_p = predict_rgcn_probabilities(rgcn_model, adj, g2l, prepared.pairs_val)
            test_p = predict_rgcn_probabilities(rgcn_model, adj, g2l, prepared.pairs_test)
            rgcn_dur = float(manifest["rgcn"].get("training_duration_sec", 0.0))
            rgcn_bundle = {
                "model": rgcn_model,
                "global_to_local": g2l,
                "adj_by_rel": adj,
                "epoch_history": rgcn_epoch_history,
                "checkpoint_path": str(rgcn_ckpt),
            }
            if logger is not None:
                logger.timings["model_training_durations_sec"]["R-GCN"] = rgcn_dur
                logger.timings["rgcn_epoch_durations_sec"] = [
                    e["duration_sec"] for e in rgcn_epoch_history
                ]
        else:
            rgcn_res = train_rgcn_link_predictor(
                prepared=prepared,
                models_dir=models_dir,
                epochs=rgcn_epochs,
                seed=seed,
                logger=logger,
            )
            val_p = rgcn_res["val_probs"]
            test_p = rgcn_res["test_probs"]
            rgcn_dur = rgcn_res["training_duration_sec"]
            rgcn_epoch_history = rgcn_res["epoch_history"]
            rgcn_bundle = {
                "model": rgcn_res["model"],
                "global_to_local": rgcn_res["graph_data"]["global_to_local"],
                "adj_by_rel": rgcn_res["graph_data"]["adj_by_rel"],
                "epoch_history": rgcn_epoch_history,
                "checkpoint_path": rgcn_res["checkpoint_path"],
            }

        all_val_probs["R-GCN"] = val_p
        all_test_probs["R-GCN"] = test_p
        all_durations["R-GCN"] = rgcn_dur

    # Persist updated checkpoint manifest
    manifest_payload = {
        "fingerprint": fingerprint,
        "seed": seed,
        "neg_ratio": neg_ratio,
        "classical_models": {
            name: {"training_duration_sec": classical_res["durations_sec"][name]}
            for name in classical_res["models"]
        },
        "rgcn": {
            "enabled": run_rgcn,
            "epochs": rgcn_epochs,
            "training_duration_sec": all_durations.get("R-GCN", 0.0),
        },
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return {
        "classical_models": classical_res["models"],
        "rgcn_bundle": rgcn_bundle,
        "val_probs": all_val_probs,
        "test_probs": all_test_probs,
        "durations_sec": all_durations,
        "rgcn_epoch_history": rgcn_epoch_history,
    }
