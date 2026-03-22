import optuna
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from preprocessing import load_data, create_target, split_and_scale
from model_eval import evaluate_model


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200),
        "max_depth": trial.suggest_int("max_depth", 3, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"])
    }

    model = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    score = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring='f1'
    ).mean()

    return score


def main():
    # Step 1: Load & preprocess data
    df = load_data("C:/Users/Agastya/OneDrive/Desktop/ML PROJECTS/Invoice Intelligence System/data/inventory.db")
    df = create_target(df)

    global X_train, X_test, y_train, y_test, scaler
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)

    # Step 2: Optuna tuning
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30)

    print("\nBest Parameters:", study.best_params)

    # Step 3: Train best model
    best_rf = RandomForestClassifier(
        **study.best_params,
        random_state=42,
        n_jobs=-1
    )

    best_rf.fit(X_train, y_train)

    # Step 4: Evaluate
    evaluate_model(best_rf, X_test, y_test, "Tuned Random Forest")

    # Step 5: Save model + scaler
    from pathlib import Path

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    joblib.dump(best_rf, model_dir / "random_forest.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("\nModel and scaler saved successfully!")


if __name__ == "__main__":
    main()