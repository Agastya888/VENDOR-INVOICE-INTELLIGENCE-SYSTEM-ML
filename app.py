import streamlit as st
import joblib
import pandas as pd

# Load models
freight_model = joblib.load("C:/Users/Agastya/OneDrive/Desktop/ML PROJECTS/Invoice Intelligence System/freight_cost_prediction/models/predict_freight_model.pkl")
flag_model = joblib.load("C:/Users/Agastya/OneDrive/Desktop/ML PROJECTS/Invoice Intelligence System/invoice_flagging/models/random_forest.pkl")

st.title("📊 Invoice Intelligence System")

# Sidebar selection
task = st.sidebar.selectbox(
    "Choose Task",
    ["Freight Prediction", "Invoice Risk Detection"]
)

st.write("---")


# =========================
# FREIGHT PREDICTION
# =========================
if task == "Freight Prediction":
    st.header("📈 Freight Cost Prediction")

    quantity = st.number_input("Quantity", min_value=0)
    dollars = st.number_input("Dollars", min_value=0)

    if st.button("Predict Freight"):
        input_df = pd.DataFrame([{
            "Quantity": quantity,
            "Dollars": dollars
        }])

        pred = freight_model.predict(input_df)[0]

        st.success(f"💰 Predicted Freight: ${round(pred, 2)}")


# =========================
# INVOICE FLAGGING
# =========================
elif task == "Invoice Risk Detection":
    st.header("🚨 Invoice Risk Detection")

    invoice_quantity = st.number_input("Invoice Quantity", min_value=0)
    invoice_dollars = st.number_input("Invoice Dollars", min_value=0)
    freight = st.number_input("Freight", min_value=0)
    total_brands = st.number_input("Total Brands", min_value=0)
    total_item_quantity = st.number_input("Total Item Quantity", min_value=0)
    days_po_to_invoice = st.number_input("Days PO to Invoice", min_value=0)
    days_to_pay = st.number_input("Days to Pay", min_value=0)  
    total_item_dollars = st.number_input("Total Item Dollars", min_value=0)

    if st.button("Predict Risk"):
        input_df = pd.DataFrame([{
            "invoice_quantity": invoice_quantity,
            "invoice_dollars": invoice_dollars,
            "Freight": freight,
            "total_brands": total_brands,
            "total_item_quantity": total_item_quantity,
            "days_po_to_invoice": days_po_to_invoice,
            "days_to_pay": days_to_pay,   
            "total_item_dollars": total_item_dollars
        }])

        
        input_df = input_df[[
            'invoice_quantity',
            'invoice_dollars',
            'Freight',
            'total_brands',
            'total_item_quantity',
            'days_po_to_invoice',
            'days_to_pay',
            'total_item_dollars'
        ]]

        pred = flag_model.predict(input_df)[0]

        # Probability
        if hasattr(flag_model, "predict_proba"):
            prob = flag_model.predict_proba(input_df)[0][1]
        else:
            prob = None

        # Output
        if pred == 1:
            if prob is not None:
                st.error(f"🚨 Risky Invoice (Probability: {prob:.2f})")
            else:
                st.error("🚨 Risky Invoice")
        else:
            if prob is not None:
                st.success(f"✅ Normal Invoice (Probability: {prob:.2f})")
            else:
                st.success("✅ Normal Invoice")