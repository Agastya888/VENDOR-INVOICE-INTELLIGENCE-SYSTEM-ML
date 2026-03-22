# 💻 Invoice Intelligence System
**Predict freight cost and detect risky invoices using machine learning.**

---

## 📑 Table of Contents
* [Overview](#-overview)
* [Problem Statement](#-problem-statement)
* [Dataset](#-dataset)
* [Tools and Technologies](#-tools-and-technologies)
* [Methods](#-methods)
* [Key Insights](#-key-insights)
* [Dashboard / Model Output](#-dashboard--model-output)
* [Project Structure](#-project-structure)
* [How to Run this Project?](#-how-to-run-this-project)
* [Results & Conclusion](#-results--conclusion)
* [Future Work](#-future-work)
* [Author & Contact](#-author--contact)

---

## 🔍 Overview
This project is an **end-to-end Machine Learning system** designed to improve invoice analysis by combining freight cost prediction and invoice risk detection into a single application with an interactive Streamlit dashboard.

## ❗ Problem Statement
Businesses often face challenges such as:
* **Inaccurate estimation** of freight costs before invoice arrival.
* **Difficulty identifying** risky or inconsistent invoices.
* **Manual processes** leading to inefficiencies in procurement and auditing.

This project aims to automate these tasks using machine learning models to provide data-driven insights.

## 📁 Dataset
* **Source:** SQLite database (`inventory.db`)
* **Contains:** Vendor invoice data and Purchase Order details.
* **Key Fields:** * Quantity, Dollars, Freight
    * Invoice and Payment dates
    * Brand and item-level details

## 🛠️ Tools and Technologies
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn, Optuna (Hyperparameter Tuning)
* **Database:** SQLite
* **Deployment:** Streamlit (Web App UI)

---

## ⚙️ Methods

### 📈 Freight Cost Prediction
* **Model Used:** Linear Regression
* **Inputs:** Quantity, Dollars
* **Goal:** Estimate freight cost before invoice arrival.

### 🚨 Invoice Risk Detection
* **Model Used:** Random Forest Classifier
* **Inputs:** * Invoice Quantity, Invoice Dollars, Freight
    * Total Brands, Total Item Quantity, Total Item Dollars
    * Days PO to Invoice, Days to Pay
* **Goal:** Classify invoices as **Risky (1)** or **Normal (0)**.

---

## 📊 Key Insights
* **Freight Cost:** Shows a strong linear relationship with invoice quantity and total value.
* **Risk Factors:** High receiving delays and mismatched invoice values are the strongest indicators of potential risk.
* **Model Performance:** Random Forest significantly improved precision, reducing false positives in risk detection.

---

## 🖼️ Dashboard / Model Output

### 📈 Freight Prediction UI
![Freight Prediction UI](images/freight_pred_dashboard.png)

### 🚨 Invoice Risk Detection UI
![Invoice Risk Detection UI](images/risk_pred_dashboard.png)

---
## 📂 Project Structure

```bash
Invoice-Intelligence-System/
│── .gitignore                 
│
│── data/
│   └── inventory.db
│
│── freight_cost_prediction/
│   ├── models/
│   │   └── predict_freight_model.pkl
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── test.py
│
│── invoice_flagging/
│   ├── models/
│   │   ├── random_forest.pkl
│   │   └── scaler.pkl
│   ├── preprocessing.py
│   ├── model_eval.py
│   └── test.py
│
│── inference/
│   ├── pred_freight.py
│   └── pred_invoice_flag.py
│
│── notebooks/
│   ├── InvoiceFlagging.ipynb
│   └── PredFreightCost.ipynb
│
│── images/
│   ├── freight_pred_dashboard.png
│   └── risk_pred_dashboard.png
│
│── app.py
│── README.md
```

## ▶️ How to Run this Project?

### 1️⃣ **Install dependencies**
```bash
pip install -r requirements.txt
```

### 2️⃣ **Run the Streamlit app**
```bash
streamlit run app.py
```
## 📈 Results & Conclusion

- Linear Regression provided a simple and interpretable solution for freight prediction.
- Random Forest achieved strong performance in detecting risky invoices.  
- The integrated Streamlit dashboard allows real-time predictions and improves usability.  

**Overall, the system successfully automates cost estimation and risk detection, reducing manual effort.**

---

## 👨‍💻 Author & Contact

**Agastya Gupta**
**Student at MIT-WPU**

- 📧 Email: [agastya.aman@gmail.com](mailto:agastya.aman@gmail.com)  
- 🔗 LinkedIn: [Agastya Gupta](https://www.linkedin.com/in/agastya-gupta-b2273432b)