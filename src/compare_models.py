import pandas as pd
import matplotlib.pyplot as plt

# Model performance
data = {
    "Model": [
        "Logistic Regression",
        "Tuned Random Forest",
        "XGBoost"
    ],
    "Accuracy": [0.8038, 0.7491, 0.7306],
    "Precision": [0.6476, 0.5184, 0.4958],
    "Recall": [0.5749, 0.7914, 0.7861],
    "F1 Score": [0.6091, 0.6265, 0.6081],
    "ROC-AUC": [0.8357, 0.8391, 0.8369]
}

df = pd.DataFrame(data)

print("\n========== MODEL COMPARISON ==========")
print(df.to_string(index=False))

# Save comparison
df.to_csv("models/final_model_comparison.csv", index=False)

# Plot
df.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("ChurnGuard AI - Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("models/model_comparison.png")
plt.show()

print("\nComparison completed!")