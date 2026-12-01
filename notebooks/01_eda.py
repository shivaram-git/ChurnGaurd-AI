
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# 1. Dataset shape
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 2. First five records
print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# 3. Dataset information
print("\n========== DATASET INFO ==========")
df.info()

# 4. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Duplicate records
print("\n========== DUPLICATES ==========")
print(df.duplicated().sum())

# 7. Target distribution
print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")
print(df["Churn"].value_counts(normalize=True) * 100)
