# Gene expression classifier

A neural network that predicts whether a gene is expressed (yes or no) from a set of numeric features per gene.

## Approach

- **Model:** a multilayer perceptron with three hidden layers (32, 16, and 8 units, ReLU activations), trained with the Adam optimizer, L2 regularization (`alpha = 0.01`), and early stopping.
- **Preprocessing:** features are standardized inside a scikit-learn `Pipeline`, so the scaler is fit only on the training portion of each split.
- **Class imbalance:** training samples are weighted so both classes contribute equally.
- **Validation:** stratified 5-fold cross-validation on the training set, reporting accuracy and AUROC per fold with their mean and standard deviation.
- **Final evaluation:** the model is refit on the full training set and scored once on a held-out test set (accuracy, AUROC, per-class precision and recall, and a ROC curve).

AUROC is computed from predicted probabilities, not from the hard class labels.

## Run it

Place `06_bio_single_train.csv` and `06_bio_single_test.csv` in the repository's `data/` folder (see [data/README.md](../data/README.md)), then:

```
python gene_expression_mlp.py
```

<!-- TODO: add your results here, for example the mean CV AUROC and the test AUROC, and a saved copy of the ROC curve. -->
