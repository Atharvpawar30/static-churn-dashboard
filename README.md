# 📊 Telco Customer Churn Prediction

A simple, small-scale Machine Learning mini project built with **Python**, **Scikit-learn**, and **Streamlit**.

## 📁 Project Structure

```text
mini project churn prediction/
├── data/
│   └── telco_churn.csv        # Telco Customer Churn dataset (7,043 rows)
├── model/
│   ├── train.py               # Logistic Regression pipeline on 6 key features
│   └── churn_pipeline.pkl     # Saved Scikit-learn pipeline
├── app.py                     # Single-page Streamlit prediction app
├── requirements.txt           # Minimal dependencies
└── README.md
```

## 🧠 Model Details

- **Algorithm:** Logistic Regression (`class_weight="balanced"`)
- **Preprocessing:** `StandardScaler` for numeric features + `OneHotEncoder` for categorical features inside a Scikit-learn `Pipeline`
- **6 Key Input Features:**
  1. `tenure` (months with the company)
  2. `MonthlyCharges` (monthly bill in USD)
  3. `Contract` (`Month-to-month`, `One year`, `Two year`)
  4. `InternetService` (`Fiber optic`, `DSL`, `No`)
  5. `TechSupport` (`No`, `Yes`, `No internet service`)
  6. `PaymentMethod` (`Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`)
- **Test Performance:** ~73% Accuracy, ~0.83 ROC-AUC, ~79% Recall on churners.

## 🚀 How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain the model:**
   ```bash
   python model/train.py
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
