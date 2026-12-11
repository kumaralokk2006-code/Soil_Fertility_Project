"""Data loading, inspection, cleaning, imputation, IQR capping, encoding, scaling, and SMOTE."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

NUMERICAL_FEATURES: list[str] = [
    "pH_CaCl2",
    "pH_H2O",
    "EC",
    "OC",
    "CaCO3",
    "P",
    "N",
    "K",
    "Elev",
]
CATEGORICAL_FEATURES: list[str] = ["LC0_Desc"]

FERTILITY_LABELS: dict[int, str] = {
    0: "Low Fertility",
    1: "Moderate Fertility",
    2: "High Fertility",
}

FEATURE_DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "pH_CaCl2": {"label": "Soil pH (CaCl2)", "unit": "pH", "step": 0.1, "min": 2.0, "max": 10.5},
    "pH_H2O": {"label": "Soil pH (H2O)", "unit": "pH", "step": 0.1, "min": 2.5, "max": 11.0},
    "EC": {"label": "Electrical Conductivity (EC)", "unit": "mS/m", "step": 0.5, "min": 0.0, "max": 200.0},
    "OC": {"label": "Organic Carbon (OC)", "unit": "g/kg", "step": 0.5, "min": 0.0, "max": 500.0},
    "CaCO3": {"label": "Calcium Carbonate (CaCO3)", "unit": "g/kg", "step": 1.0, "min": 0.0, "max": 950.0},
    "P": {"label": "Phosphorus (P)", "unit": "mg/kg", "step": 0.5, "min": 0.0, "max": 300.0},
    "N": {"label": "Total Nitrogen (N)", "unit": "g/kg", "step": 0.1, "min": 0.0, "max": 50.0},
    "K": {"label": "Extractable Potassium (K)", "unit": "mg/kg", "step": 1.0, "min": 0.0, "max": 2000.0},
    "Elev": {"label": "Elevation", "unit": "m", "step": 5.0, "min": -100.0, "max": 3500.0},
}


@dataclass
class PreprocessedData:
    """Container for train/test splits, transformers, and feature metadata."""

    raw_df: pd.DataFrame
    clean_df: pd.DataFrame
    X_train_df: pd.DataFrame
    X_test_df: pd.DataFrame
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    X_train_resampled: np.ndarray
    y_train: np.ndarray
    y_train_resampled: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    numerical_features: list[str]
    categorical_features: list[str]
    categorical_categories: dict[str, list[str]]
    scaler: StandardScaler
    label_encoder: LabelEncoder
    medians: dict[str, float]
    modes: dict[str, str]
    iqr_bounds: dict[str, tuple[float, float]]
    smote_counts_before: dict[int, int]
    smote_counts_after: dict[int, int]
    target_column: str


def resolve_input_file(project_dir: Path, candidates: list[str]) -> Path:
    """Find the first matching file in project_dir (case-insensitive fallback)."""
    for name in candidates:
        candidate = project_dir / name
        if candidate.exists():
            return candidate
    lower_map = {p.name.lower(): p for p in project_dir.glob("*.csv")}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    raise FileNotFoundError(f"None of {candidates} found in {project_dir}")


def load_and_merge_dataset(project_dir: Path) -> tuple[pd.DataFrame, str]:
    """Load target labels CSV and merge with OriginalSoilDataset.csv when needed."""
    label_path = resolve_input_file(
        project_dir,
        [
            "Data labels Relative for soil fertility.csv",
            "Data Labels - Relative for Soil Fertility.csv",
        ],
    )
    labels_df = pd.read_csv(label_path, low_memory=False)

    target_candidates = [
        c for c in labels_df.columns if "fertility" in c.lower() or "target" in c.lower()
    ]
    target_col = target_candidates[0] if target_candidates else labels_df.columns[-1]

    # Check if label file lacks raw soil properties and merge with OriginalSoilDataset.csv
    has_raw_soil_cols = any(col in labels_df.columns for col in ["pH_CaCl2", "pH_H2O", "OC", "N", "P", "K"])
    if not has_raw_soil_cols:
        orig_path = resolve_input_file(
            project_dir,
            ["OriginalSoil dataset.csv", "OriginalSoilDataset.csv"],
        )
        orig_df = pd.read_csv(orig_path, low_memory=False)
        left_key = "POINTID" if "POINTID" in orig_df.columns else orig_df.columns[0]
        right_key = "point_id" if "point_id" in labels_df.columns else labels_df.columns[0]
        merged_df = orig_df.merge(
            labels_df, left_on=left_key, right_on=right_key, how="inner"
        )
        return merged_df, target_col

    return labels_df, target_col


def build_feature_matrix(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Deduplicate, drop missing targets, and select domain-relevant soil features."""
    work_df = df.drop_duplicates().copy()
    work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)

    selected_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    missing_cols = [c for c in selected_cols if c not in work_df.columns]
    if missing_cols:
        raise ValueError(f"Expected columns missing from dataset: {missing_cols}")

    clean_df = work_df[selected_cols + [target_col]].copy()
    X_raw = work_df[selected_cols].copy()
    y_raw = work_df[target_col].copy()
    return clean_df, X_raw, y_raw


def preprocess_pipeline(project_dir: Path, test_size: float = 0.2, random_state: int = 42) -> PreprocessedData:
    """Execute leakage-free preprocessing: split first, then impute, IQR-cap, scale, and SMOTE."""
    raw_df, target_col = load_and_merge_dataset(project_dir)
    clean_df, X_raw, y_raw = build_feature_matrix(raw_df, target_col)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)

    # Record category order before encoding so inference aligns cleanly
    categorical_categories: dict[str, list[str]] = {}
    for col in CATEGORICAL_FEATURES:
        cats = sorted(X_raw[col].dropna().astype(str).unique().tolist())
        categorical_categories[col] = cats

    # Stratified 80/20 split BEFORE fitting imputer, IQR bounds, scaler, or SMOTE
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_encoded,
        test_size=test_size,
        stratify=y_encoded,
        random_state=random_state,
    )
    X_train_raw = X_train_raw.copy()
    X_test_raw = X_test_raw.copy()

    # Missing value imputation fitted on X_train only
    medians: dict[str, float] = {}
    for col in NUMERICAL_FEATURES:
        med = float(X_train_raw[col].median())
        medians[col] = med
        X_train_raw[col] = X_train_raw[col].fillna(med)
        X_test_raw[col] = X_test_raw[col].fillna(med)

    modes: dict[str, str] = {}
    for col in CATEGORICAL_FEATURES:
        mode_val = str(X_train_raw[col].mode(dropna=True).iloc[0])
        modes[col] = mode_val
        X_train_raw[col] = X_train_raw[col].fillna(mode_val).astype(str)
        X_test_raw[col] = X_test_raw[col].fillna(mode_val).astype(str)

    # Outlier handling via IQR capping (winsorization) using X_train bounds only
    iqr_bounds: dict[str, tuple[float, float]] = {}
    for col in NUMERICAL_FEATURES:
        q1 = float(X_train_raw[col].quantile(0.25))
        q3 = float(X_train_raw[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_bounds[col] = (lower, upper)
        X_train_raw[col] = np.where(
            X_train_raw[col] < lower,
            lower,
            np.where(X_train_raw[col] > upper, upper, X_train_raw[col]),
        )
        X_test_raw[col] = np.where(
            X_test_raw[col] < lower,
            lower,
            np.where(X_test_raw[col] > upper, upper, X_test_raw[col]),
        )

    # One-hot encode nominal categorical features with drop_first=True
    X_train_enc = pd.get_dummies(X_train_raw, columns=CATEGORICAL_FEATURES, drop_first=True, dtype=int)
    X_test_enc = pd.get_dummies(X_test_raw, columns=CATEGORICAL_FEATURES, drop_first=True, dtype=int)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)
    feature_names = X_train_enc.columns.tolist()

    # Standard scaling fitted on X_train only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    # Check class imbalance in y_train and apply SMOTE on training set only
    unique, counts = np.unique(y_train, return_counts=True)
    smote_counts_before = {int(k): int(v) for k, v in zip(unique, counts)}

    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    unique_after, counts_after = np.unique(y_train_resampled, return_counts=True)
    smote_counts_after = {int(k): int(v) for k, v in zip(unique_after, counts_after)}

    return PreprocessedData(
        raw_df=raw_df,
        clean_df=clean_df,
        X_train_df=X_train_enc,
        X_test_df=X_test_enc,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        X_train_resampled=X_train_resampled,
        y_train=y_train,
        y_train_resampled=y_train_resampled,
        y_test=y_test,
        feature_names=feature_names,
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        categorical_categories=categorical_categories,
        scaler=scaler,
        label_encoder=label_encoder,
        medians=medians,
        modes=modes,
        iqr_bounds=iqr_bounds,
        smote_counts_before=smote_counts_before,
        smote_counts_after=smote_counts_after,
        target_column=target_col,
    )


def build_single_sample_dataframe(
    payload: dict[str, Any],
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Transform a raw API input dictionary into the exact aligned feature vector."""
    feature_names: list[str] = metadata["feature_names"]
    num_features: list[str] = metadata["numerical_features"]
    medians: dict[str, float] = metadata["medians"]
    iqr_bounds: dict[str, list[float]] = metadata["iqr_bounds"]

    row: dict[str, float | int] = {col: 0 for col in feature_names}
    for col in num_features:
        raw_val = payload.get(col, medians[col])
        val = medians[col] if raw_val is None else float(raw_val)
        lower, upper = iqr_bounds[col]
        val = float(np.where(val < lower, lower, np.where(val > upper, upper, val)))
        row[col] = val

    land_cover = str(payload.get("LC0_Desc", metadata["modes"]["LC0_Desc"]))
    dummy_col = f"LC0_Desc_{land_cover}"
    if dummy_col in row:
        row[dummy_col] = 1

    return pd.DataFrame([row], columns=feature_names)


def export_feature_metadata(
    data: PreprocessedData,
    cluster_tier_map: dict[int, str],
    output_path: Path,
) -> None:
    """Save feature names, preprocessing statistics, class names, and cluster labels to JSON."""
    class_mapping = {
        str(int(cls_val)): FERTILITY_LABELS.get(int(cls_val), f"Class {cls_val}")
        for cls_val in data.label_encoder.classes_
    }
    payload = {
        "feature_names": data.feature_names,
        "numerical_features": data.numerical_features,
        "categorical_features": data.categorical_features,
        "categorical_categories": data.categorical_categories,
        "medians": data.medians,
        "modes": data.modes,
        "iqr_bounds": {k: [float(v[0]), float(v[1])] for k, v in data.iqr_bounds.items()},
        "class_mapping": class_mapping,
        "cluster_tier_map": {str(k): v for k, v in cluster_tier_map.items()},
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "smote_counts_before": data.smote_counts_before,
        "smote_counts_after": data.smote_counts_after,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
