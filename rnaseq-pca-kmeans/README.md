# RNA-seq PCA and clustering

An exploratory analysis of an RNA-seq expression table (TPM values) with samples from two conditions (WT and LiY) at two timepoints (p18 and L1). The goal is to see how the samples group, and how much one outlier sample and the choice of transformation change the picture.

## Scripts

| Script | What it does |
| --- | --- |
| `pca_tpm.py` | PCA on standardized TPM values. Samples are colored by condition and shaped by timepoint. |
| `pca_kmeans_log2.py` | PCA on standardized log2(TPM + 1) values, followed by k-means (k = 4) on the first two components. Samples are colored by cluster and shaped by timepoint, with cluster centroids marked. |
| `sample_labels.py` | Shared helpers: loads the table and reads condition and timepoint from each sample name. |

## Approach

- The table is transposed so each row is a sample and each column is a gene, and each gene is standardized before PCA.
- Each analysis is run twice: once on all samples, and once after removing `WT_p18_1`, which separates from every other sample in the first PCA.
- The second script applies a log2(TPM + 1) transformation first, so a few very highly expressed genes do not dominate the components.
- K-means is run on the PC1 and PC2 scores, and the clusters can be compared against the known condition and timepoint labels.

## Run it

Place `TPM_LiY_WT_excludeSpecials.tsv` in the repository's `data/` folder (see [data/README.md](../data/README.md)), then run from this folder:

```
python pca_tpm.py
python pca_kmeans_log2.py
```

<!-- TODO: add saved copies of the PCA plots here, and a sentence on what the clusters showed. -->
