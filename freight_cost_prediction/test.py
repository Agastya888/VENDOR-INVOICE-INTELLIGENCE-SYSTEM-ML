# WHENEVER WE NEED TO RETRAIN THE MODEL WE WILL RUN THIS FILE
import joblib
from pathlib import Path

from data_preprocessing import load_vendor_invoice_data, prepare_features, split_data
from model_evaluation import (
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model
)


def main():
    db_path = "C:/Users/Agastya/OneDrive/Desktop/ML PROJECTS/Invoice Intelligence System/data/inventory.db"
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    # Load data
    df = load_vendor_invoice_data(db_path)

    # Prepare data
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train models
    m1 = train_linear_regression(X_train, y_train)
    m2 = train_decision_tree(X_train, y_train)
    m3 = train_random_forest(X_train, y_train)

    # Evaluate models
    results = []
    results.append(evaluate_model(m1, X_test, y_test, "Linear Regression"))
    results.append(evaluate_model(m2, X_test, y_test, "Decision Tree Regression"))
    results.append(evaluate_model(m3, X_test, y_test, "Random Forest Regression"))

    # Select best model (lowest MAE)
    best_model_info = min(results, key=lambda x: x["mae"])
    best_model_name = best_model_info["model_name"]

    best_model = {
        "Linear Regression": m1,
        "Decision Tree Regression": m2,
        "Random Forest Regression": m3
    }[best_model_name]

    # Save best model
    model_path = model_dir / "predict_freight_model.pkl"
    joblib.dump(best_model, model_path)

    print(f"\nBest model saved: {best_model_name}")
    print(f"Model path: {model_path}")


if __name__ == "__main__":
    main()