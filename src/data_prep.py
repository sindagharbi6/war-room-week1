
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Dynamic project path
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"


def load_and_split_data():
    """Load, split and scale data without data leakage."""

    print(f"Loading data from {DATA_PATH}...")

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Separate features and target
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # Split data FIRST
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Scale only selected features
    scaler = StandardScaler()

    features_to_scale = ["MedInc", "HouseAge"]

    # Fit only on training data
    X_train.loc[:, features_to_scale] = scaler.fit_transform(
        X_train[features_to_scale]
    )

    # Transform test data
    X_test.loc[:, features_to_scale] = scaler.transform(
        X_test[features_to_scale]
    )

    print("Data prepared successfully!")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
