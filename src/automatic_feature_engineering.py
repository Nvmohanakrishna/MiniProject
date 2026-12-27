"""Leakage-free feature engineering & Knowledge Graph tensor construction."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from ml.features import FEATURE_NAMES, TrainIndicationIndex, build_feature_matrix
from ml.kg_data import KnowledgeGraphStore, load_knowledge_graph
from ml.train import sample_negative_pairs
from src.training_logger import TrainingLogger


@dataclass
class PreparedPrimeKGData:
    kg: KnowledgeGraphStore
    pairs_train: List[Tuple[int, int]]
    pairs_val: List[Tuple[int, int]]
    pairs_test: List[Tuple[int, int]]
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    train_positive_pairs: List[Tuple[int, int]]
    feature_names: List[str]
    feature_engineering_duration_sec: float


def prepare_primekg_features(
    data_dir: Path,
    neg_ratio: int = 1,
    seed: int = 42,
    logger: Optional[TrainingLogger] = None,
) -> PreparedPrimeKGData:
    """Build leakage-free 70/15/15 splits and biological KG feature matrices."""
    t0 = time.perf_counter()
    if logger is not None:
        logger.log("Feature engineering started on PrimeKG combined graph.")

    kg = load_knowledge_graph(data_dir)
    positive_pairs = sorted(kg.indication_pairs)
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

    # Strictly use ONLY training positive edges inside TrainIndicationIndex
    train_pos_pairs = [pair for pair, lbl in zip(pairs_train, y_train) if lbl == 1]
    train_idx = TrainIndicationIndex.from_pairs(train_pos_pairs)

    X_train = build_feature_matrix(kg, train_idx, pairs_train)
    X_val = build_feature_matrix(kg, train_idx, pairs_val)
    X_test = build_feature_matrix(kg, train_idx, pairs_test)

    dur = round(time.perf_counter() - t0, 2)
    if logger is not None:
        logger.timings["feature_engineering_duration_sec"] = dur
        logger.log(
            f"Feature engineering completed in {dur:.2f} seconds "
            f"(train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, features={len(FEATURE_NAMES)})."
        )

    return PreparedPrimeKGData(
        kg=kg,
        pairs_train=pairs_train,
        pairs_val=pairs_val,
        pairs_test=pairs_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        train_positive_pairs=train_pos_pairs,
        feature_names=list(FEATURE_NAMES),
        feature_engineering_duration_sec=dur,
    )


def prepare_tabular_features(
    csv_path: Path,
    target_column: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build leak-free train/val/test preprocessing pipeline for a standalone tabular CSV."""
    df = pd.read_csv(csv_path).dropna(subset=[target_column]).copy()
    y_raw = df[target_column]
    X = df.drop(columns=[target_column])

    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=32)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "classes": le.classes_.tolist(),
    }
