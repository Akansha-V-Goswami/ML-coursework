"""PCA of RNA-seq TPM values, with and without an outlier sample.

Each sample is plotted on PC1/PC2, colored by condition (WT vs. LiY) and
shaped by timepoint (p18 vs. L1). The analysis is run twice: on all samples,
and again after removing the outlier sample.

Expected input (not included in this repository), placed in ../data/:
    TPM_LiY_WT_excludeSpecials.tsv   (rows = genes, columns = samples)
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sample_labels import (
    OUTLIER_SAMPLE,
    TIMEPOINT_MARKERS,
    get_condition,
    get_timepoint,
    load_samples_by_genes,
)

CONDITION_COLORS = {"WT": "blue", "LiY": "red"}

LEGEND_ELEMENTS = [
    Line2D([0], [0], marker="o", color="w", label="WT",
           markerfacecolor="blue", markersize=8),
    Line2D([0], [0], marker="o", color="w", label="LiY",
           markerfacecolor="red", markersize=8),
    Line2D([0], [0], marker="o", color="k", label="p18",
           linestyle="None", markersize=8),
    Line2D([0], [0], marker="s", color="k", label="L1",
           linestyle="None", markersize=8),
]


def run_pca(data):
    """Standardize each gene, then project the samples onto two components."""
    scaled = StandardScaler().fit_transform(data)
    pca = PCA(n_components=2)
    scores = pca.fit_transform(scaled)
    pca_df = pd.DataFrame(scores, index=data.index, columns=["PC1", "PC2"])
    return pca_df, pca


def plot_pca(pca_df, pca, title):
    """Scatter the samples on PC1/PC2 with a label next to each point."""
    plt.figure()
    for sample in pca_df.index:
        x, y = pca_df.loc[sample, "PC1"], pca_df.loc[sample, "PC2"]
        plt.scatter(
            x, y,
            color=CONDITION_COLORS[get_condition(sample)],
            marker=TIMEPOINT_MARKERS[get_timepoint(sample)],
            s=60,
        )
        plt.text(x, y, sample, fontsize=8)

    plt.legend(handles=LEGEND_ELEMENTS, title="Condition / Timepoint")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}% variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}% variance)")
    plt.title(title)
    plt.show()


def main():
    data = load_samples_by_genes()

    pca_df, pca = run_pca(data)
    plot_pca(pca_df, pca, "PCA with Outlier")

    data_no_outlier = data.drop(index=OUTLIER_SAMPLE)
    pca_df_no_outlier, pca_no_outlier = run_pca(data_no_outlier)
    plot_pca(pca_df_no_outlier, pca_no_outlier, "PCA without Outlier")


if __name__ == "__main__":
    main()
