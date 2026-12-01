
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

# Create a validation set from training data
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Best parameters from RandomizedSearchCV
model = RandomForestClassifier(
    n_estimators=500,
    min_samples_split=2,
    min_samples_leaf=6,
    max_features="sqrt",
    max_depth=8,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\n========== TRAINING RANDOM FOREST ==========")

model.fit(X_subtrain, y_subtrain)

# Get churn probabilities
y_prob = model.predict_proba(X_val)[:, 1]

# Test different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

results = []

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\nThreshold: {threshold}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/threshold_comparison.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nThreshold tuning completed!")
