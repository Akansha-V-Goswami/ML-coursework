"""Shared helpers for reading the TPM table and labeling samples.

Sample names encode the condition (WT or LiY) and the timepoint (p18 or L1),
for example `WT_p18_1`.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TPM_PATH = DATA_DIR / "TPM_LiY_WT_excludeSpecials.tsv"

# Sample that separates from every other sample on the first PCA
OUTLIER_SAMPLE = "WT_p18_1"

# Marker shape per timepoint
TIMEPOINT_MARKERS = {"p18": "o", "L1": "s"}


def load_samples_by_genes(path=TPM_PATH):
    """Read the TPM table (genes x samples) and return samples x genes."""
    df = pd.read_csv(path, sep="\t", index_col=0)
    return df.T


def get_condition(sample_name):
    if "WT" in sample_name:
        return "WT"
    elif "LiY" in sample_name:
        return "LiY"


def get_timepoint(sample_name):
    if "p18" in sample_name:
        return "p18"
    elif "L1" in sample_name:
        return "L1"
