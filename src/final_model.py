
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load complete training and test datasets
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Selected threshold
THRESHOLD = 0.50

# Create final model with best parameters
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=8,
    min_samples_split=2,
    min_samples_leaf=6,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\n========== FINAL MODEL TRAINING ==========")

# Train using complete training data
model.fit(X_train, y_train)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
y_pred = (y_prob >= THRESHOLD).astype(int)

# Evaluate
print("\n========== FINAL MODEL RESULTS ==========")

print("Threshold :", THRESHOLD)
print("Accuracy  :", round(accuracy_score(y_test, y_pred), 4))
print("Precision :", round(precision_score(y_test, y_pred), 4))
print("Recall    :", round(recall_score(y_test, y_pred), 4))
print("F1 Score  :", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC   :", round(roc_auc_score(y_test, y_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save final model
joblib.dump(model, "models/final_churn_model.pkl")

# Save model features for the application
joblib.dump(list(X_train.columns), "models/model_features.pkl")

print("\nFinal model saved successfully!")
