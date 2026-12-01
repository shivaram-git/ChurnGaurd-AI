
import pandas as pd

def clean_data():

    # Load original dataset
    df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    print("Missing values before cleaning:")
    print(df.isnull().sum())

    # Remove rows with missing values
    df = df.dropna()

    # Check duplicates before removing customerID
    print("\nDuplicate records:", df.duplicated().sum())

    df = df.drop_duplicates()

    # Remove customer ID after duplicate checking
    df = df.drop(columns=["customerID"])

    # Save cleaned dataset
    df.to_csv(
        "data/processed/cleaned_churn.csv",
        index=False
    )

    print("\nCleaning completed!")
    print("Final dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    clean_data()
