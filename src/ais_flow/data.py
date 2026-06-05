from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


DEFAULT_LABEL_CANDIDATES = [
    "Prognosis",
    "label",
    "Label",
    "target",
    "Target",
    "y",
    "Y",
    "class",
    "Class",
    "outcome",
]


def read_tabular_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format: {path}")


def parse_feature_columns(raw: str | Iterable[str] | None) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        values = [item.strip() for item in raw.replace(";", ",").split(",")]
    else:
        values = [str(item).strip() for item in raw]
    return [item for item in values if item]


def detect_label_column(df: pd.DataFrame, label_column: str | None = None) -> str:
    if label_column:
        if label_column not in df.columns:
            raise ValueError(f"Label column {label_column!r} was not found")
        return label_column
    for col in DEFAULT_LABEL_CANDIDATES:
        if col in df.columns:
            return col
    return str(df.columns[-1])


def encode_labels(y: np.ndarray) -> tuple[np.ndarray, dict]:
    unique_labels = np.unique(y)
    if len(unique_labels) == 2:
        label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
        encoded = np.array([label_map[v] for v in y], dtype=np.int64)
        return encoded, label_map
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y).astype(np.int64)
    label_map = {label: int(i) for i, label in enumerate(encoder.classes_)}
    return encoded, label_map


def build_feature_frame(
    df: pd.DataFrame,
    label_col: str | None,
    feature_columns: list[str] | None,
) -> pd.DataFrame:
    if feature_columns:
        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        X_df = df[feature_columns].copy()
    else:
        drop_cols = [label_col] if label_col and label_col in df.columns else []
        X_df = df.drop(columns=drop_cols).copy()

    non_numeric = [
        col for col in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[col])
    ]
    if non_numeric:
        raise ValueError(f"All feature columns must be numeric: {non_numeric}")
    if X_df.isnull().any().any():
        raise ValueError("Input contains missing feature values")
    return X_df


def load_and_preprocess_data(
    labeled_path: str | Path,
    unlabeled_path: str | Path | None = None,
    test_size: float = 0.2,
    label_column: str | None = None,
    feature_columns: str | Iterable[str] | None = None,
    random_state: int = 42,
):
    print("\n" + "=" * 60)
    print("Loading and preprocessing data")
    print("=" * 60)

    df = read_tabular_file(labeled_path)
    label_col = detect_label_column(df, label_column)
    feature_cols = parse_feature_columns(feature_columns)
    X_df = build_feature_frame(df, label_col, feature_cols)
    y_raw = df[label_col].values
    y, label_map = encode_labels(y_raw)

    print(f"  Labeled data shape  : {df.shape}")
    print(f"  Label column        : {label_col}")
    print(f"  Feature columns     : {list(X_df.columns)}")
    print(f"  Class distribution  : {dict(zip(*np.unique(y, return_counts=True)))}")

    X = X_df.values.astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    if unlabeled_path:
        df_u = read_tabular_file(unlabeled_path)
        unlabeled_label = label_col if label_col in df_u.columns else None
        X_u_df = build_feature_frame(df_u, unlabeled_label, list(X_df.columns))
        X_unlabeled = scaler.transform(X_u_df.values.astype(np.float32)).astype(
            np.float32
        )
        print(f"  Unlabeled data shape: {X_unlabeled.shape}")
    else:
        X_unlabeled = X_train.copy()
        print("  No unlabeled data provided. Training data will be used for SSL.")

    metadata = {
        "feature_columns": list(X_df.columns),
        "label_column": label_col,
        "label_map": label_map,
        "scaler": scaler,
    }
    print(f"  Train / test split  : {len(X_train)} / {len(X_test)}")
    return X_train, X_test, y_train, y_test, X_unlabeled, metadata
