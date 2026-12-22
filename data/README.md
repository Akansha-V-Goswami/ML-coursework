# Data

Place data files in this folder:

| File | Used by | Format |
| --- | --- | --- |
| `06_bio_single_train.csv` | `gene-expression-mlp` | One row per gene: `gene_id`, numeric feature columns, binary `expressed` target |
| `06_bio_single_test.csv` | `gene-expression-mlp` | Same columns as the training file |
| `TPM_LiY_WT_excludeSpecials.tsv` | `rnaseq-pca-kmeans` | Tab-separated TPM table: rows are genes, columns are samples named by condition and timepoint (for example `WT_p18_1`) |

The decision tree and encoder-decoder projects generate their own data.
