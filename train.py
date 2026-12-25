"""Trains the random forest model and saves it as model.pkl."""
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

FEATURES = [
    "changed_files",
    "build_duration",
    "previous_test_failures",
    "dependency_changes",
    "previous_build_errors",
]

data = pd.read_csv("data/cicd_build_training_dataset.csv")
X, y = data[FEATURES], data["build_status"]  # 1 = failed, 0 = succeeded

model = RandomForestClassifier(n_estimators=200, random_state=42)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=folds)
print(f"Training rows            : {len(data)}")
print(f"5-fold accuracy          : {scores.mean():.3f}")

model.fit(X, y)
for name, value in sorted(zip(FEATURES, model.feature_importances_), key=lambda p: -p[1]):
    print(f"Importance {name:<24}: {value:.3f}")

with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "features": FEATURES}, f)
print("Saved model.pkl")
