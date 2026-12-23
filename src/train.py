
import pickle
from pathlib import Path

from xgboost import XGBRegressor

from data_prep import load_and_split_data

# Project path
BASE_DIR = Path(__file__).resolve().parent.parent

# Artifacts folder
ARTIFACT_DIR = BASE_DIR / "artifacts"


def train_and_save_model():
    """Train the model and save it."""

    # Create artifacts directory
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Load prepared data
    X_train, X_test, y_train, y_test = load_and_split_data()

    print("Training XGBoost Regressor...")

    # Create model
    model = XGBRegressor(
        n_estimators=100,
        max_depth=3
    )

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    score = model.score(X_test, y_test)

    print(f"Model R2 Score on Test Set: {score:.4f}")

    # Save model
    model_path = ARTIFACT_DIR / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"Model successfully saved to: {model_path}")


if __name__ == "__main__":
    train_and_save_model()
