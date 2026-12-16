# 📊 Telco Customer Churn Prediction & Intelligence Dashboard

An end-to-end Machine Learning and Business Intelligence solution built with **Python**, **Scikit-learn**, **XGBoost**, **Plotly**, and **Streamlit**.

---

## 📁 Project Structure

```text
mini project churn prediction/
├── data/
│   └── telco_churn.csv        # IBM Telco Customer Churn Dataset (7,043 rows)
├── model/
│   ├── train.py               # ML training pipeline (StandardScaler + OneHotEncoder + XGBoost)
│   └── churn_pipeline.pkl     # Exported end-to-end Scikit-Learn pipeline
├── app.py                     # Interactive Streamlit & Plotly Dashboard
├── requirements.txt           # Project dependencies
└── README.md                  # Documentation and presentation guide
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-train the Model Pipeline
The dataset is downloaded and model artifact is already trained and saved. To retrain:
```bash
python model/train.py
```
**Model Highlights:**
- **ROC-AUC:** ~0.845
- **Imbalance Handling:** `scale_pos_weight` tuned to achieve **80% recall** on churners.
- **Pipeline encapsulation:** No data leakage; raw inputs can be piped directly into `.predict_proba()`.

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
This automatically launches the application in your browser at `http://localhost:8501`.

---

## 🖥️ Dashboard Capabilities (Indian Telecom Market Edition - ₹ INR)

1. **Customer Segments (Current, At-Risk, Loyal)**:
   - **👥 Current Active Customers:** 5,174 subscribers generating ₹3.17 Crore/month.
   - **⚠️ Customers Who Can Churn:** 1,118 high-risk subscribers (₹14.2 Lakhs/month at risk) identified by the XGBoost pipeline.
   - **👑 Loyal Champions:** 1,586 long-term subscribers eligible for Privilege Club rewards.
   - Interactive subscriber table with Indian customer names, telecom circles (Mumbai, Delhi, Bengaluru, etc.), and UPI payment methods.

2. **Product Popularity (Most vs. Least Purchased Visuals)**:
   - **🏆 Most Purchased:** Mobile Calling (90.3%) and High-Speed Fiber Broadband (78.3%).
   - **⚠️ Least Purchased:** Cyber Security (28.7%) and Dedicated Tech Support (29.0%).
   - Strategic insight on bundling least-purchased services to reduce churn by 65%.

3. **Retention Offers for Churning Customers**:
   - **Annual Fiber Saver Pack:** Pay for 10 months, get 2 months free + free Wi-Fi 6 router.
   - **Bollywood & Sports OTT Bonanza:** 10% discount + 1-year Disney+ Hotstar & SonyLIV.
   - **VIP Priority Care:** Dedicated relationship manager + free 4-hr home tech support.
   - **UPI Auto-Pay Cashback:** ₹200 instant cashback on PhonePe / Google Pay NACH mandate.
   - **1-Click WhatsApp / SMS Outreach Generator** with Hinglish and English templates.

4. **Loyalty Rewards for Retained Customers**:
   - Tiered Loyalty Club (Silver Circle, Gold Club, Platinum Diamond).
   - Speed Boosters (+100 Mbps), Annual OTT Passes, and ₹1,000 Amazon India vouchers.
   - Milestone appreciation greetings generator.

5. **Instant Customer Risk & Reward Lookup**:
   - Interactive subscriber simulator in ₹ Indian Rupees with real-time churn hazard gauge and tailored prescriptions.

---

## 🎙️ Key Presentation Talking Points

* **End-to-End Pipeline Integrity:** Scikit-Learn's `Pipeline` integrates both preprocessing (`StandardScaler` and `OneHotEncoder`) with `XGBClassifier`. Raw records from the dashboard bypass error-prone manual transformations.
* **Cost-Sensitive Learning:** Telecom churn is inherently imbalanced (~73% non-churn, 27% churn). By calculating `scale_pos_weight = (y == 0).sum() / (y == 1).sum()`, the classifier penalizes false negatives, capturing 80% of churn candidates.
* **Actionable Business Value:** Unlike static reports, the web application provides an interactive decision-support tool enabling retention specialists and customer service managers to test counter-offers and retention strategies in real time.
