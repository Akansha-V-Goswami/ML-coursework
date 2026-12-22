"""Rebuild a given regression tree with scikit-learn and use it to predict.

The exercise starts from a drawn decision tree that predicts a temperature
from four features (temp_1, temp_2, average, friend). This script builds a
small synthetic training set, one row per leaf, chosen so that
DecisionTreeRegressor learns a tree with the same leaf values, and then
predicts the value for one query point.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# -----------------------------------
# 1. Synthetic training data: one row per leaf of the target tree
# -----------------------------------
data = pd.DataFrame({
    "temp_1": [
        35,  # <= 44.5 & avg <= 46.8 -> 41.0
        48,  # >  44.5 & avg <= 46.8 -> 45.0
        52,  # <= 55.5 & avg >  46.8 -> 51.8
        57,  # >  55.5 & avg >  46.8 -> 57.0
        63,  # <= 67.5 & avg <= 80.8 -> 63.9
        65,  # <= 67.5 & avg >  80.8 -> 75.3
        72,  # >  67.5 & avg <= 75.6 -> 73.0
        75,  # >  67.5 & avg >  75.6 -> 80.5
    ],
    "temp_2": [40, 40, 40, 40, 40, 40, 40, 40],
    "average": [
        44,  # <= 46.8
        44,  # <= 46.8
        55,  # >  46.8
        55,  # >  46.8
        70,  # <= 80.8
        85,  # >  80.8
        70,  # <= 75.6
        85,  # >  75.6
    ],
    "friend": [30, 30, 30, 30, 30, 30, 30, 30],
})

targets = np.array([41.0, 45.0, 51.8, 57.0, 63.9, 75.3, 73.0, 80.5])

# -----------------------------------
# 2. Train the tree
# -----------------------------------
model = DecisionTreeRegressor(max_depth=4, random_state=0)
model.fit(data, targets)

# -----------------------------------
# 3. Predict for the query point
# -----------------------------------
X_query = pd.DataFrame([{
    "temp_1": 35,
    "temp_2": 39,
    "average": 44,
    "friend": 30,
}])

prediction = model.predict(X_query)
print("Predicted value:", prediction[0])
