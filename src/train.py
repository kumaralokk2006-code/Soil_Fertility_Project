"""End-to-end training, evaluation, hyperparameter tuning, XAI plots, and artifact export."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when invoked as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier

from src.preprocess import (
    FERTILITY_LABELS,
    NUMERICAL_FEATURES,
    PreprocessedData,
    export_feature_metadata,
    preprocess_pipeline,
)
from src.unsupervised import run_unsupervised_assessment


def generate_eda_figures(data: PreprocessedData, figures_dir: Path, reports_dir: Path) -> None:
    """Generate and save Phase 1 EDA plots and summary tables."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = data.clean_df.copy()
    target_col = data.target_column
    df["Fertility_Label"] = df[target_col].map(FERTILITY_LABELS)

    # Save grouped mean statistics table
    grouped_means = df.groupby("Fertility_Label")[NUMERICAL_FEATURES].mean().round(3)
    grouped_means.to_csv(reports_dir / "eda_grouped_means.csv")

    # 1. Target class distribution: Count plot with bar labels + Pie chart
    order = ["Low Fertility", "Moderate Fertility", "High Fertility"]
    counts = df["Fertility_Label"].value_counts().reindex(order)
    colors = ["#d95f02", "#1b9e77", "#7570b3"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax0 = sns.countplot(
        data=df,
        x="Fertility_Label",
        order=order,
        hue="Fertility_Label",
        hue_order=order,
        palette=colors,
        legend=False,
        ax=axes[0],
    )
    for container in ax0.containers:
        ax0.bar_label(container, fmt="%d", padding=3, fontsize=10, fontweight="bold")
    ax0.set_title("Soil Fertility Class Distribution (Count)", fontweight="bold")
    ax0.set_xlabel("Fertility Category")
    ax0.set_ylabel("Sample Count")
    ax0.set_ylim(0, counts.max() * 1.15)

    axes[1].pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        explode=(0.02, 0.02, 0.02),
    )
    axes[1].set_title("Soil Fertility Class Proportions", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_target_distribution.png", dpi=150)
    plt.close()

    # 2. Histograms with KDE for all numerical soil features
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for ax, col in zip(axes.flat, NUMERICAL_FEATURES):
        sns.histplot(df[col].dropna(), kde=True, bins=35, color="#2b5c8f", ax=ax)
        ax.set_title(f"{col} Distribution", fontweight="bold")
        ax.set_xlabel(col)
    plt.suptitle("Numerical Soil Feature Distributions (with KDE)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_feature_histograms.png", dpi=150)
    plt.close()

    # 3. Boxplots for outlier visualization across numerical features
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for ax, col in zip(axes.flat, NUMERICAL_FEATURES):
        sns.boxplot(x=df[col].dropna(), color="#1b9e77", ax=ax)
        ax.set_title(f"{col} Boxplot (Outliers)", fontweight="bold")
        ax.set_xlabel(col)
    plt.suptitle("Outlier Diagnostics for Numerical Soil Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_feature_boxplots.png", dpi=150)
    plt.close()

    # 4. Triangular Correlation Heatmap
    corr_cols = NUMERICAL_FEATURES + [target_col]
    corr = df[corr_cols].corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Triangular Correlation Heatmap of Soil Properties & Fertility", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close()


def evaluate_classifier(
    name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Compute required multiclass classification metrics on the test split."""
    y_pred = model.predict(X_test)
    metrics: dict[str, Any] = {
        "Model": name,
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Macro_F1": float(f1_score(y_test, y_pred, average="macro")),
        "Weighted_F1": float(f1_score(y_test, y_pred, average="weighted")),
        "Macro_Precision": float(precision_score(y_test, y_pred, average="macro")),
        "Macro_Recall": float(recall_score(y_test, y_pred, average="macro")),
        "Cohens_Kappa": float(cohen_kappa_score(y_test, y_pred)),
    }
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
        metrics["Log_Loss"] = float(log_loss(y_test, y_prob))
        metrics["ROC_AUC_OVR"] = float(roc_auc_score(y_test, y_prob, multi_class="ovr"))
    else:
        metrics["Log_Loss"] = np.nan
        metrics["ROC_AUC_OVR"] = np.nan
    return metrics


def get_base_models(random_state: int = 42) -> dict[str, Any]:
    """Instantiate the 8 classical & ensemble baseline models specified in the PRD."""
    return {
        "Logistic Regression": LogisticRegression(
            solver="lbfgs", max_iter=500, random_state=random_state
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Linear SVM": LinearSVC(random_state=random_state, max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "XGBoost": XGBClassifier(
            eval_metric="mlogloss", random_state=random_state, n_jobs=-1
        ),
        "LightGBM": LGBMClassifier(
            random_state=random_state, n_jobs=-1, verbose=-1
        ),
    }


def tune_top_ensemble(
    winner_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """Run RandomizedSearchCV(n_iter=10, cv=5, scoring='f1_macro') on top ensemble."""
    if winner_name == "XGBoost":
        estimator = XGBClassifier(eval_metric="mlogloss", random_state=random_state, n_jobs=-1)
        param_dist = {
            "n_estimators": [100, 150, 200, 300],
            "max_depth": [3, 5, 7, 9],
            "learning_rate": [0.03, 0.05, 0.1, 0.2],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
        }
    elif winner_name == "LightGBM":
        estimator = LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1)
        param_dist = {
            "n_estimators": [100, 150, 200, 300],
            "max_depth": [-1, 5, 8, 12],
            "num_leaves": [15, 31, 50, 70],
            "learning_rate": [0.03, 0.05, 0.1, 0.2],
            "subsample": [0.8, 0.9, 1.0],
        }
    else:
        estimator = RandomForestClassifier(n_jobs=-1, random_state=random_state)
        param_dist = {
            "n_estimators": [100, 150, 200, 300],
            "max_depth": [None, 10, 15, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
        }

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=10,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def save_explainability_figures(
    best_model: Any,
    lr_model: LogisticRegression,
    data: PreprocessedData,
    y_pred_best: np.ndarray,
    figures_dir: Path,
    winner_label: str,
) -> None:
    """Save Confusion Matrix, Feature Importances, LR Coefficients, and Shallow Decision Tree."""
    class_names = [FERTILITY_LABELS[int(c)] for c in data.label_encoder.classes_]

    # 1. Confusion Matrix (raw counts and percentages)
    cm_counts = confusion_matrix(data.y_test, y_pred_best)
    cm_pct = cm_counts.astype(float) / cm_counts.sum(axis=1, keepdims=True) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(
        cm_counts,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{winner_label} - Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")

    sns.heatmap(
        cm_pct,
        annot=True,
        fmt=".1f",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
    )
    axes[1].set_title(f"{winner_label} - Confusion Matrix (%)", fontweight="bold")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Class")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix_best_model.png", dpi=150)
    plt.close()

    # 2. Top 10 Feature Importances (feature_importances_)
    if hasattr(best_model, "feature_importances_"):
        importances = np.asarray(best_model.feature_importances_, dtype=float)
        importances = importances / (importances.sum() if importances.sum() > 0 else 1.0)
        fi_df = (
            pd.DataFrame({"Feature": data.feature_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(10)
        )
        plt.figure(figsize=(9, 5))
        sns.barplot(
            data=fi_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="viridis",
            legend=False,
        )
        plt.title(f"Top 10 Feature Importances ({winner_label})", fontweight="bold")
        plt.xlabel("Normalized Importance Score")
        plt.ylabel("Soil Feature")
        plt.tight_layout()
        plt.savefig(figures_dir / "top10_feature_importances.png", dpi=150)
        plt.close()

    # 3. Logistic Regression Mean Absolute Coefficients (Linear Interpretability)
    coef_abs = np.abs(lr_model.coef_).mean(axis=0)
    coef_df = (
        pd.DataFrame({"Feature": data.feature_names, "MeanAbsCoef": coef_abs})
        .sort_values("MeanAbsCoef", ascending=False)
        .head(10)
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=coef_df,
        x="MeanAbsCoef",
        y="Feature",
        hue="Feature",
        palette="magma",
        legend=False,
    )
    plt.title("Top 10 Logistic Regression Mean |Coefficient| Magnitude", fontweight="bold")
    plt.xlabel("Mean Absolute Standardized Coefficient")
    plt.ylabel("Soil Feature")
    plt.tight_layout()
    plt.savefig(figures_dir / "logistic_regression_coefficients.png", dpi=150)
    plt.close()

    # 4. Shallow Decision Tree (max_depth=3) for human-readable soil fertility rules
    shallow_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    shallow_tree.fit(data.X_train_df.values, data.y_train)
    plt.figure(figsize=(16, 8))
    plot_tree(
        shallow_tree,
        feature_names=data.feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.title("Shallow Decision Tree (max_depth=3) - Human-Readable Soil Fertility Rules", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "decision_tree_rules.png", dpi=150)
    plt.close()


def main() -> None:
    """Execute full soil quality assessment and fertility prediction pipeline."""
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    reports_dir = PROJECT_ROOT / "reports"
    models_dir = PROJECT_ROOT / "models"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1 & 2: Loading, Merging & Leakage-Free Preprocessing ===")
    data = preprocess_pipeline(PROJECT_ROOT, test_size=0.2, random_state=42)
    print(f"Merged dataset shape: {data.raw_df.shape}")
    print(f"Train shape (scaled): {data.X_train_scaled.shape}, Test shape: {data.X_test_scaled.shape}")
    print(f"SMOTE class counts before: {data.smote_counts_before}")
    print(f"SMOTE class counts after : {data.smote_counts_after}")

    generate_eda_figures(data, figures_dir, reports_dir)
    print(f"Saved EDA figures to {figures_dir}")

    print("\n=== Phase 3: Unsupervised Soil Quality Assessment (PCA + K-Means) ===")
    unsup = run_unsupervised_assessment(
        data=data,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
        final_k=3,
        random_state=42,
    )

    print("\n=== Phase 4: Supervised Model Training & Comparison ===")
    base_models = get_base_models(random_state=42)
    trained_models: dict[str, Any] = {}
    metric_rows: list[dict[str, Any]] = []

    for name, model in base_models.items():
        model.fit(data.X_train_resampled, data.y_train_resampled)
        trained_models[name] = model
        metrics = evaluate_classifier(name, model, data.X_test_scaled, data.y_test)
        metric_rows.append(metrics)
        print(
            f"  {name:22s} | Acc={metrics['Accuracy']:.4f} | "
            f"Macro_F1={metrics['Macro_F1']:.4f} | Kappa={metrics['Cohens_Kappa']:.4f}"
        )

    # Build Stacking Ensemble from top 3 diverse models (Linear/Distance + Bagging + Boosting)
    stack_estimators = [
        ("lr", LogisticRegression(solver="lbfgs", max_iter=500, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)),
        ("lgbm", LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)),
    ]
    stack_model = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=LogisticRegression(solver="lbfgs", max_iter=500, random_state=42),
        cv=3,
        n_jobs=-1,
    )
    stack_model.fit(data.X_train_resampled, data.y_train_resampled)
    trained_models["Stacking Ensemble"] = stack_model
    stack_metrics = evaluate_classifier("Stacking Ensemble", stack_model, data.X_test_scaled, data.y_test)
    metric_rows.append(stack_metrics)
    print(
        f"  {'Stacking Ensemble':22s} | Acc={stack_metrics['Accuracy']:.4f} | "
        f"Macro_F1={stack_metrics['Macro_F1']:.4f} | Kappa={stack_metrics['Cohens_Kappa']:.4f}"
    )

    # Identify top-performing tunable tree ensemble (RF, XGBoost, or LightGBM)
    ensemble_candidates = [r for r in metric_rows if r["Model"] in {"Random Forest", "XGBoost", "LightGBM"}]
    ensemble_candidates.sort(key=lambda r: (-r["Macro_F1"], r["Log_Loss"]))
    top_ensemble_name = ensemble_candidates[0]["Model"]

    print(f"\n=== Hyperparameter Tuning via RandomizedSearchCV on {top_ensemble_name} ===")
    search = tune_top_ensemble(
        top_ensemble_name, data.X_train_resampled, data.y_train_resampled, random_state=42
    )
    tuned_model = search.best_estimator_
    tuned_name = f"Tuned {top_ensemble_name}"
    trained_models[tuned_name] = tuned_model
    print(f"Best CV Macro F1: {search.best_score_:.4f}")
    print(f"Best Params: {search.best_params_}")

    tuned_metrics = evaluate_classifier(tuned_name, tuned_model, data.X_test_scaled, data.y_test)
    metric_rows.append(tuned_metrics)

    comparison_df = (
        pd.DataFrame(metric_rows)
        .sort_values(by=["Macro_F1", "Accuracy", "Log_Loss"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    print("\n=== Model Comparison Table ===")
    print(comparison_df.round(4).to_string(index=False))

    # Plot Model Comparison bar chart
    plt.figure(figsize=(11, 5.5))
    plot_df = comparison_df.melt(
        id_vars="Model", value_vars=["Accuracy", "Macro_F1"], var_name="Metric", value_name="Score"
    )
    sns.barplot(data=plot_df, x="Score", y="Model", hue="Metric", palette=["#2b5c8f", "#1b9e77"])
    plt.xlim(max(0.85, float(plot_df["Score"].min()) - 0.03), 1.005)
    plt.title("Supervised Classifier Comparison (Accuracy vs Macro F1-Score)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison_bar.png", dpi=150)
    plt.close()

    # Final Diagnostics & Explainability for tuned winning model
    y_pred_best = tuned_model.predict(data.X_test_scaled)
    target_names = [FERTILITY_LABELS[int(c)] for c in data.label_encoder.classes_]
    print(f"\n=== Classification Report ({tuned_name}) ===")
    print(classification_report(data.y_test, y_pred_best, target_names=target_names, digits=4))

    save_explainability_figures(
        best_model=tuned_model,
        lr_model=trained_models["Logistic Regression"],
        data=data,
        y_pred_best=y_pred_best,
        figures_dir=figures_dir,
        winner_label=tuned_name,
    )

    # Phase 5: Export deployment artifacts
    joblib.dump(tuned_model, models_dir / "best_model.joblib")
    joblib.dump(data.scaler, models_dir / "scaler.joblib")
    joblib.dump(data.label_encoder, models_dir / "label_encoder.joblib")
    joblib.dump(unsup.kmeans_model, models_dir / "kmeans_model.joblib")
    joblib.dump(unsup.pca_model, models_dir / "pca_model.joblib")
    export_feature_metadata(data, unsup.cluster_tier_map, models_dir / "feature_names.json")
    print(f"\nExported all deployment artifacts to {models_dir}")


if __name__ == "__main__":
    main()
