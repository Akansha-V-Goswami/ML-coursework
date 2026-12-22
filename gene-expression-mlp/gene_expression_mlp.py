"""Neural network classifier for gene expression (expressed vs. not expressed).

Trains a scikit-learn multilayer perceptron with stratified 5-fold
cross-validation, then refits on the full training set and evaluates on a
held-out test set (accuracy, AUROC, classification report, ROC curve).

Expected input (not included in this repository), placed in ../data/:
    06_bio_single_train.csv
    06_bio_single_test.csv
Each file has a `gene_id` column, a binary `expressed` target column, and
numeric feature columns.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATH = DATA_DIR / "06_bio_single_train.csv"
TEST_PATH = DATA_DIR / "06_bio_single_test.csv"

ID_COLUMN = "gene_id"
TARGET_COLUMN = "expressed"
N_FOLDS = 5
RANDOM_STATE = 42


def load_features_and_target(path):
    """Read a CSV and split it into a feature matrix and a target vector."""
    df = pd.read_csv(path)
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN]).values
    y = df[TARGET_COLUMN].values
    return X, y


def build_model():
    """Standardize features, then fit a three-hidden-layer MLP."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(32, 16, 8),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.001,
            max_iter=2000,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )),
    ])


def fit_balanced(model, X, y):
    """Fit with sample weights that balance the two classes."""
    weights = compute_sample_weight(class_weight="balanced", y=y)
    model.fit(X, y, mlp__sample_weight=weights)
    return model


def cross_validate(X, y):
    """Stratified k-fold cross-validation; prints per-fold and summary scores."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    accuracies, aurocs = [], []

    print("Running Stratified K-Fold Cross Validation...\n")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        model = fit_balanced(build_model(), X[train_idx], y[train_idx])

        y_pred = model.predict(X[val_idx])
        y_prob = model.predict_proba(X[val_idx])[:, 1]  # AUROC needs probabilities

        acc = accuracy_score(y[val_idx], y_pred)
        auc = roc_auc_score(y[val_idx], y_prob)
        accuracies.append(acc)
        aurocs.append(auc)
        print(f"Fold {fold} Accuracy: {acc:.4f} | AUROC: {auc:.4f}")

    print("\nAverage CV Accuracy:", np.mean(accuracies))
    print("Std Dev CV Accuracy:", np.std(accuracies))
    print("Average CV AUROC:", np.mean(aurocs))
    print("Std Dev CV AUROC:", np.std(aurocs))


def evaluate_on_test(model, X_test, y_test):
    """Print test metrics and plot the ROC curve."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_prob)

    print("\n==============================")
    print("Test Set Evaluation")
    print("==============================")
    print("Test Accuracy:", accuracy_score(y_test, y_pred))
    print("Test AUROC:", test_auc)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {test_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")  # random baseline
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()


def main():
    X_train, y_train = load_features_and_target(TRAIN_PATH)
    X_test, y_test = load_features_and_target(TEST_PATH)

    cross_validate(X_train, y_train)

    final_model = fit_balanced(build_model(), X_train, y_train)
    evaluate_on_test(final_model, X_test, y_test)


if __name__ == "__main__":
    main()
