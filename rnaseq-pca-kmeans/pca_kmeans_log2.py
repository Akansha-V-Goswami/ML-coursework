"""PCA of log2(TPM + 1) values followed by k-means clustering.

Samples are projected onto PC1/PC2, then grouped into four clusters with
k-means run on those two components. Points are colored by cluster and
shaped by timepoint (p18 vs. L1); cluster centroids are drawn as X marks.
The analysis is run twice: on all samples, and again after removing the
outlier sample.

Expected input (not included in this repository), placed in ../data/:
    TPM_LiY_WT_excludeSpecials.tsv   (rows = genes, columns = samples)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sample_labels import (
    OUTLIER_SAMPLE,
    TIMEPOINT_MARKERS,
    get_timepoint,
    load_samples_by_genes,
)

N_CLUSTERS = 4
RANDOM_STATE = 42

CLUSTER_COLORS = {0: "tab:blue", 1: "tab:orange", 2: "tab:green", 3: "tab:red"}

CLUSTER_LEGEND = [
    Line2D([0], [0], marker="o", color="w", label=f"Cluster {i}",
           markerfacecolor=CLUSTER_COLORS[i], markersize=9)
    for i in range(N_CLUSTERS)
]
TIMEPOINT_LEGEND = [
    Line2D([0], [0], marker="o", color="k", linestyle="None", label="p18"),
    Line2D([0], [0], marker="s", color="k", linestyle="None", label="L1"),
]


def run_pca_kmeans(data):
    """Standardize, reduce to two components, and cluster on those components."""
    scaled = StandardScaler().fit_transform(data)
    pca = PCA(n_components=2)
    scores = pca.fit_transform(scaled)
    pca_df = pd.DataFrame(scores, index=data.index, columns=["PC1", "PC2"])

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
    pca_df["Cluster"] = kmeans.fit_predict(pca_df[["PC1", "PC2"]])
    return pca_df, pca, kmeans.cluster_centers_


def plot_pca_kmeans(pca_df, pca, centroids, title):
    """Scatter the samples by cluster and timepoint, with centroids overlaid."""
    plt.figure(figsize=(8, 6))
    for sample in pca_df.index:
        row = pca_df.loc[sample]
        plt.scatter(
            row["PC1"], row["PC2"],
            color=CLUSTER_COLORS[int(row["Cluster"])],
            marker=TIMEPOINT_MARKERS[get_timepoint(sample)],
            s=70,
            edgecolor="k",
            alpha=0.85,
        )
        plt.text(row["PC1"], row["PC2"], sample, fontsize=8)

    plt.scatter(
        centroids[:, 0], centroids[:, 1],
        marker="X",
        s=250,
        c=[CLUSTER_COLORS[i] for i in range(N_CLUSTERS)],
        edgecolor="black",
        linewidth=1.5,
    )

    plt.legend(handles=CLUSTER_LEGEND + TIMEPOINT_LEGEND,
               title="K-means Cluster / Timepoint")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}% variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}% variance)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def main():
    data = np.log2(load_samples_by_genes() + 1)

    plot_pca_kmeans(*run_pca_kmeans(data),
                    title="PCA + K-means (WITH Outlier, log2(TPM+1))")

    data_no_outlier = data.drop(index=OUTLIER_SAMPLE)
    plot_pca_kmeans(*run_pca_kmeans(data_no_outlier),
                    title="PCA + K-means (WITHOUT Outlier, log2(TPM+1))")


if __name__ == "__main__":
    main()
