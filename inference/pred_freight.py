import joblib
import pandas as pd

MODEL_PATH = "C:/Users/Agastya/OneDrive/Desktop/ML PROJECTS/Invoice Intelligence System/freight_cost_prediction/models/predict_freight_model.pkl"


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained freight cost prediction model.
    """
    return joblib.load(model_path)


def predict_freight_cost(input_data: dict):
    """
    Predict freight cost for new vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame with predicted freight cost
    """
    model = load_model()

    # Convert input dict to DataFrame
    input_df = pd.DataFrame([input_data])

    # Prediction
    input_df["Predicted_Freight($)"] = model.predict(input_df).round()

    return input_df


if __name__ == "__main__":
    sample = {
        "Quantity": 100,
        "Dollars": 5000
    }

    result = predict_freight_cost(sample)
    print(result)