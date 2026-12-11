"""Unsupervised soil quality assessment using PCA and K-Means clustering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.preprocess import FERTILITY_LABELS, PreprocessedData


@dataclass
class UnsupervisedResults:
    """Artifacts and evaluation metrics from PCA and K-Means clustering."""

    pca_model: PCA
    kmeans_model: KMeans
    k_metrics_df: pd.DataFrame
    cluster_summary_df: pd.DataFrame
    cluster_tier_map: dict[int, str]
    explained_variance_ratio: np.ndarray


def assign_cluster_tiers(cluster_summary: pd.DataFrame) -> dict[int, str]:
    """Rank clusters into Low, Moderate, and High soil quality tiers by nutrient/pH profile."""
    # Rank by composite z-score across pH_CaCl2, K, EC, and CaCO3 (or pH_CaCl2 if k==3)
    score_cols = [c for c in ["pH_CaCl2", "pH_H2O", "K", "EC", "CaCO3"] if c in cluster_summary.columns]
    normed = (cluster_summary[score_cols] - cluster_summary[score_cols].mean()) / (
        cluster_summary[score_cols].std().replace(0, 1.0)
    )
    composite_score = normed.mean(axis=1)
    ordered_clusters = composite_score.sort_values().index.tolist()

    tier_names = ["Low Soil Quality", "Moderate Soil Quality", "High Soil Quality"]
    if len(ordered_clusters) == 3:
        return {int(cid): tier_names[idx] for idx, cid in enumerate(ordered_clusters)}

    return {
        int(cid): f"Tier {idx + 1} Soil Quality" for idx, cid in enumerate(ordered_clusters)
    }


def run_unsupervised_assessment(
    data: PreprocessedData,
    figures_dir: Path,
    reports_dir: Path,
    final_k: int = 3,
    random_state: int = 42,
) -> UnsupervisedResults:
    """Fit PCA(n_components=2) and K-Means (k=2..7), plot diagnostics, and interpret tiers."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    X_scaled = data.X_train_scaled
    y_true = data.y_train

    # 1. PCA (2 components) on scaled training samples
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    print(
        f"[PCA] Explained Variance Ratio: PC1={evr[0]:.4f}, PC2={evr[1]:.4f}, "
        f"Total={evr.sum():.4f}"
    )

    pca_df = pd.DataFrame(
        {
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "Fertility": [FERTILITY_LABELS.get(int(v), str(v)) for v in y_true],
        }
    )

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Fertility",
        hue_order=["Low Fertility", "Moderate Fertility", "High Fertility"],
        palette={"Low Fertility": "#d95f02", "Moderate Fertility": "#1b9e77", "High Fertility": "#7570b3"},
        alpha=0.55,
        s=18,
        edgecolor=None,
    )
    plt.title(
        f"2D PCA Projection of Soil Samples by Fertility Class\n"
        f"(PC1: {evr[0]*100:.1f}%, PC2: {evr[1]*100:.1f}%, Cumulative: {evr.sum()*100:.1f}%)"
    )
    plt.xlabel(f"Principal Component 1 ({evr[0]*100:.1f}% variance)")
    plt.ylabel(f"Principal Component 2 ({evr[1]*100:.1f}% variance)")
    plt.legend(title="True Fertility Class", frameon=True)
    plt.tight_layout()
    plt.savefig(figures_dir / "pca_2d_fertility.png", dpi=150)
    plt.close()

    # 2. K-Means across k in {2, 3, 4, 5, 6, 7}
    k_values = [2, 3, 4, 5, 6, 7]
    metrics_rows: list[dict[str, float | int]] = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        cluster_labels = km.fit_predict(X_scaled)
        inertia = float(km.inertia_)
        sil = float(
            silhouette_score(
                X_scaled,
                cluster_labels,
                sample_size=min(5000, len(X_scaled)),
                random_state=random_state,
            )
        )
        ch = float(calinski_harabasz_score(X_scaled, cluster_labels))
        db = float(davies_bouldin_score(X_scaled, cluster_labels))
        metrics_rows.append(
            {
                "k": k,
                "inertia": inertia,
                "silhouette_score": sil,
                "calinski_harabasz_index": ch,
                "davies_bouldin_index": db,
            }
        )

    k_metrics_df = pd.DataFrame(metrics_rows)
    k_metrics_df.to_csv(reports_dir / "kmeans_metrics.csv", index=False)
    print("\n[K-Means Evaluation Metrics (k=2..7)]")
    print(k_metrics_df.round(4).to_string(index=False))

    # Plot 2x2 K-Means evaluation curves
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_specs = [
        ("inertia", "Elbow Method (Inertia - Lower Better)", "Inertia", "#2b5c8f"),
        ("silhouette_score", "Silhouette Score (5K Sample - Higher Better)", "Silhouette Score", "#1b9e77"),
        ("calinski_harabasz_index", "Calinski-Harabasz Index (Higher Better)", "CH Index", "#7570b3"),
        ("davies_bouldin_index", "Davies-Bouldin Index (Lower Better)", "DB Index", "#d95f02"),
    ]
    for ax, (col, title, ylabel, color) in zip(axes.flat, plot_specs):
        ax.plot(k_metrics_df["k"], k_metrics_df[col], marker="o", linewidth=2, color=color)
        ax.axvline(final_k, linestyle="--", color="gray", alpha=0.7, label=f"Selected k={final_k}")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(k_values)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.suptitle("K-Means Soil Quality Clustering Evaluation (k = 2 to 7)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "kmeans_evaluation_metrics.png", dpi=150)
    plt.close()

    # 3. Fit final K-Means (k=3 for Low / Moderate / High Soil Quality tiers)
    kmeans_final = KMeans(n_clusters=final_k, n_init=10, random_state=random_state)
    final_labels = kmeans_final.fit_predict(X_scaled)

    # Compute cluster centroids in original feature units
    centroids_original = data.scaler.inverse_transform(kmeans_final.cluster_centers_)
    centroids_df = pd.DataFrame(centroids_original, columns=data.feature_names)
    centroids_df.index.name = "cluster_id"

    # Compute actual mean soil properties per cluster on unscaled training features
    train_unscaled = data.X_train_df.copy()
    train_unscaled["cluster_id"] = final_labels
    cluster_summary = train_unscaled.groupby("cluster_id")[data.numerical_features].mean()
    cluster_counts = train_unscaled["cluster_id"].value_counts().sort_index()
    cluster_summary["sample_count"] = cluster_counts

    cluster_tier_map = assign_cluster_tiers(cluster_summary)
    cluster_summary["soil_quality_tier"] = cluster_summary.index.map(cluster_tier_map)
    cluster_summary = cluster_summary.reset_index()
    cluster_summary.to_csv(reports_dir / "cluster_summary.csv", index=False)

    print("\n[Final K-Means Cluster Summary (Original Scale Means)]")
    print(cluster_summary.round(2).to_string(index=False))

    # Plot 2D PCA colored by K-Means Soil Quality Cluster
    pca_df["Cluster"] = [f"Cluster {c}: {cluster_tier_map[int(c)]}" for c in final_labels]
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="Set2",
        alpha=0.55,
        s=18,
        edgecolor=None,
    )
    centroids_pca = pca.transform(kmeans_final.cluster_centers_)
    plt.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        c="black",
        s=180,
        marker="X",
        label="Cluster Centroids",
        zorder=5,
    )
    plt.title(f"2D PCA Projection Colored by K-Means Soil Quality Tiers (k={final_k})")
    plt.xlabel(f"Principal Component 1 ({evr[0]*100:.1f}% variance)")
    plt.ylabel(f"Principal Component 2 ({evr[1]*100:.1f}% variance)")
    plt.legend(title="Soil Quality Cluster", frameon=True)
    plt.tight_layout()
    plt.savefig(figures_dir / "pca_2d_kmeans_clusters.png", dpi=150)
    plt.close()

    return UnsupervisedResults(
        pca_model=pca,
        kmeans_model=kmeans_final,
        k_metrics_df=k_metrics_df,
        cluster_summary_df=cluster_summary,
        cluster_tier_map=cluster_tier_map,
        explained_variance_ratio=evr,
    )
