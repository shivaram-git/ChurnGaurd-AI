
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load training and testing data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Base model
rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

# Hyperparameter combinations
param_grid = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [None, 8, 12, 16, 20],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 6],
    "max_features": ["sqrt", 0.7],
    "class_weight": [None, "balanced", "balanced_subsample"]
}

# Randomized search with 5-fold cross-validation
search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=15,
    scoring={
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    },
    refit="f1",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\n========== STARTING HYPERPARAMETER TUNING ==========")

# Fit only on training data
search.fit(X_train, y_train)

# Best model
best_model = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(search.best_score_, 4))

# Evaluate once on the test set
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\n========== TUNED RANDOM FOREST RESULTS ==========")

print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1 Score :", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save tuned model
joblib.dump(best_model, "models/tuned_random_forest.pkl")

print("\nTuned model saved successfully!")
