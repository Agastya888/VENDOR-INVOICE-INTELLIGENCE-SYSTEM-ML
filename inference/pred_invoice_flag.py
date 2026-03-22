import joblib
import pandas as pd

MODEL_PATH = "models/predict_flag_invoice.pkl"


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained classifier model.
    """
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model


def predict_invoice_flag(input_data: dict):
    """
    Predict invoice flag for new vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame with predicted flag
    """
    model = load_model()

    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])

    # Prediction
    input_df["Flag_Invoice"] = model.predict(input_df)

    return input_df


if __name__ == "__main__":
    sample = {
        "invoice_quantity": 100,
        "invoice_dollars": 5000,
        "Freight": 200,
        "total_brands": 5,
        "total_item_quantity": 120,
        "days_po_to_invoice": 10,
        "total_item_dollars": 4800
    }

    result = predict_invoice_flag(sample)
    print(result)