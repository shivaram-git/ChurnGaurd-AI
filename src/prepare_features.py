
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_churn.csv")

# Separate target and features
X = df.drop(columns=["Churn"])
y = df["Churn"].map({"Yes": 1, "No": 0})

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Display results
print("Feature shape:", X.shape)
print("Target shape:", y.shape)

print("\nFirst 5 feature records:")
print(X.head())

print("\nTarget distribution:")
print(y.value_counts())

# Save prepared features
X.to_csv("data/processed/X.csv", index=False)
y.to_csv("data/processed/y.csv", index=False)

print("\nFeature preparation completed!")
