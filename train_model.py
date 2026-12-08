import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


DATA_FILE = "rb_feature_dataset.csv"
MODEL_FILE = "rb_model.pkl"
TEST_SEASON = 2025
TARGET = "rushing_yards"


def main():
    print("ACE THE PARLAY ASSISTANT - MODEL TRAINING")

    df = pd.read_csv(DATA_FILE)

    if "season" not in df.columns or TARGET not in df.columns:
        raise ValueError("Dataset must contain 'season' and 'rushing_yards'.")

    # Only use features calculated from games BEFORE the game being predicted.
    feature_cols = [
        col for col in df.columns
        if col.startswith(("season_avg_", "last5_avg_", "last5_std_"))
    ]

    if not feature_cols:
        raise ValueError(
            "No historical feature columns found. Check calculate_historical_features()."
        )

    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["season", TARGET]).copy()

    train_df = df[df["season"] < TEST_SEASON].copy()
    test_df = df[df["season"] == TEST_SEASON].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Need both seasons before {TEST_SEASON} and data from {TEST_SEASON} "
            "for a chronological evaluation."
        )

    X_train = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_train = train_df[TARGET]
    X_test = test_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_test = test_df[TARGET]

    evaluation_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print(f"Training rows (seasons before {TEST_SEASON}): {len(train_df)}")
    print(f"Testing rows (season {TEST_SEASON}): {len(test_df)}")
    print(f"Historical features: {len(feature_cols)}")

    evaluation_model.fit(X_train, y_train)
    predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    # Estimate prediction-error spread from the held-out season.
    residual_std = float(np.std(y_test.to_numpy() - predictions, ddof=1))
    residual_std = max(residual_std, 1.0)

    print("\n===== HELD-OUT EVALUATION =====")
    print(f"MAE:  {mae:.2f} rushing yards")
    print(f"RMSE: {rmse:.2f} rushing yards")
    print(f"R^2:  {r2:.3f}")
    print(f"Test residual standard deviation: {residual_std:.2f}")

    # Refit on all available seasons for the live app.
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_all = df[TARGET]

    final_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        ))
    ])
    final_model.fit(X_all, y_all)

    bundle = {
        "model": final_model,
        "feature_cols": feature_cols,
        "residual_std": residual_std,
        "test_season": TEST_SEASON,
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2)
    }
    joblib.dump(bundle, MODEL_FILE)

    print(f"\nFinal model trained on {len(df)} rows.")
    print(f"Saved model as: {MODEL_FILE}")
    print("You can now launch the Streamlit app.")


if __name__ == "__main__":
    main()
