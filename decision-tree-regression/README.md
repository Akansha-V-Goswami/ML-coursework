# Decision tree reconstruction

A short exercise in how regression trees make predictions. Starting from a drawn decision tree that predicts a temperature from four features (`temp_1`, `temp_2`, `average`, `friend`), the script:

1. Builds a small synthetic training set with one row per leaf of the tree, choosing feature values that fall on the correct side of each split.
2. Fits a scikit-learn `DecisionTreeRegressor` (maximum depth 4) to that data.
3. Predicts the value for a query point (`temp_1 = 35`, `temp_2 = 39`, `average = 44`, `friend = 30`).

The query follows the leftmost path of the tree, and the script prints a predicted value of 41.0.

## Run it

No data files are needed.

```
python decision_tree_reconstruction.py
```
