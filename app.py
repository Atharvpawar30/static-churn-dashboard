import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib, os

# Page Configuration & Clean Adaptive Styling
st.set_page_config(page_title="Bharat Telecom - Churn & Loyalty Suite", layout="wide", page_icon="🇮🇳")
st.markdown("""
<style>
    .main-title { font-size: 2.1rem; font-weight: 800; color: #1E3A8A; margin-bottom: 0.1rem; }
    .main-subtitle { font-size: 1rem; color: #64748B; margin-bottom: 1.2rem; }
    .card { border-radius: 10px; padding: 14px 18px; margin-bottom: 12px; border: 1px solid rgba(128,128,128,0.2); }
    .card-blue { background: rgba(59, 130, 246, 0.08); border-left: 5px solid #3B82F6; }
    .card-red { background: rgba(239, 68, 68, 0.08); border-left: 5px solid #EF4444; }
    .card-green { background: rgba(16, 185, 129, 0.08); border-left: 5px solid #10B981; }
    .card-amber { background: rgba(245, 158, 11, 0.08); border-left: 5px solid #F59E0B; }
</style>
""", unsafe_allow_html=True)

# ----------------- Data & ML Pipeline Loader -----------------
@st.cache_resource
def load_pipeline():
    path = os.path.join(os.path.dirname(__file__), 'model', 'churn_pipeline.pkl')
    return joblib.load(path if os.path.exists(path) else 'model/churn_pipeline.pkl')

@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), 'data', 'telco_churn.csv')
    df = pd.read_csv(path if os.path.exists(path) else 'data/telco_churn.csv')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(df['MonthlyCharges'])
    df['MonthlyCharges_INR'] = (df['MonthlyCharges'] * 15).round()
    df['TotalCharges_INR'] = (df['TotalCharges'] * 15).round()
    
    names = ["Rajesh Sharma", "Priya Patel", "Amit Verma", "Sneha Iyer", "Vikram Singh", "Ananya Sen", "Rohan Gupta", "Pooja Nair", "Suresh Kumar", "Deepika Rao", "Rahul Mehta", "Kavita Reddy", "Swati Bose", "Neha Agarwal"]
    circles = ["Mumbai", "Delhi NCR", "Bengaluru", "Hyderabad", "Pune", "Chennai", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow"]
    pay_map = {'Electronic check': 'UPI (PhonePe / GPay)', 'Mailed check': 'Cash / Cheque at Store', 'Bank transfer (automatic)': 'Net Banking / NACH Auto-Debit', 'Credit card (automatic)': 'Credit / Debit Card Auto-Pay'}
    
    np.random.seed(42)
    df['Customer_Name'] = [names[i % len(names)] for i in range(len(df))]
    df['Circle'] = [circles[i % len(circles)] for i in range(len(df))]
    df['Payment_Mode_India'] = df['PaymentMethod'].map(pay_map).fillna('UPI (PhonePe / GPay)')
    return df

pipeline, df = load_pipeline(), load_data()

@st.cache_data
def get_segments(d):
    clean_d = d.copy()
    X = clean_d.drop(columns=['customerID', 'Churn', 'MonthlyCharges_INR', 'TotalCharges_INR', 'Customer_Name', 'Circle', 'Payment_Mode_India'])
    clean_d['Churn_Probability'] = pipeline.predict_proba(X)[:, 1]
    active = clean_d[clean_d['Churn'] == 'No'].copy()
    at_risk = active[active['Churn_Probability'] >= 0.55].sort_values('Churn_Probability', ascending=False).copy()
    loyal = active[(active['tenure'] >= 24) & (active['Contract'] != 'Month-to-month') & (active['Churn_Probability'] < 0.20)].sort_values('tenure', ascending=False).copy()
    return active, at_risk, loyal

active_cust, at_risk_cust, loyal_cust = get_segments(df)

# ----------------- Navigation -----------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063822.png", width=55)
    st.markdown("## **Bharat Telecom Suite**")
    st.caption("AI-Powered Churn & Loyalty Management")
    st.markdown("---")
    menu = st.radio("Navigation Menu:", [
        "1️⃣ Customer Segments (Current, At-Risk, Loyal)",
        "2️⃣ Product Popularity (Most vs. Least Purchased)",
        "3️⃣ Retention Offers for Churning Customers",
        "4️⃣ Loyalty Rewards for Retained Customers",
        "5️⃣ Instant Customer Risk & Reward Lookup"
    ])
    st.markdown("---")
    st.markdown(f"**Market Stats:**<br>• Active: **5,174**<br>• Billing: **₹3.17 Cr/mo**<br>• At-Risk: **{len(at_risk_cust):,}**<br>• Loyal: **{len(loyal_cust):,}**", unsafe_allow_html=True)

# Helper to render clean cards
def render_kpi_card(title, count, rev, status, css_class, text_color):
    return f"""<div class="card {css_class}">
        <h4 style="margin:0; color:{text_color};">{title}</h4>
        <h2 style="margin:4px 0;">{count}</h2>
        <p style="margin:0; opacity:0.8; font-size:0.9rem;">Monthly Revenue: <b>₹{rev:,.1f} Lakhs</b></p>
        <p style="margin:2px 0 0 0; color:{text_color}; font-weight:600; font-size:0.85rem;">{status}</p>
    </div>"""

# ================= 1. CUSTOMER SEGMENTS =================
if menu.startswith("1️⃣"):
    st.markdown('<div class="main-title">🇮🇳 Subscriber Health & Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Real-time breakdown of Current Active Subscribers, Customers at Risk of Churning, and Loyal Champions.</div>', unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown(render_kpi_card("👥 1. Current Active Customers", "5,174", active_cust['MonthlyCharges_INR'].sum()/100000, "Healthy & Active", "card-blue", "#1D4ED8"), unsafe_allow_html=True)
    with c2: st.markdown(render_kpi_card("⚠️ 2. Customers Who Can Churn", f"{len(at_risk_cust):,}", at_risk_cust['MonthlyCharges_INR'].sum()/100000, "Urgent Intervention Needed", "card-red", "#DC2626"), unsafe_allow_html=True)
    with c3: st.markdown(render_kpi_card("👑 3. Loyal Champions", f"{len(loyal_cust):,}", loyal_cust['MonthlyCharges_INR'].sum()/100000, "Eligible for Privilege Rewards", "card-green", "#059669"), unsafe_allow_html=True)
    
    st.markdown("---")
    choice = st.radio("Select Category to Display:", [f"🚨 Customers Who Can Churn ({len(at_risk_cust):,})", f"👑 Loyal Customer Base ({len(loyal_cust):,})", f"👥 All Current Active ({len(active_cust):,})"], horizontal=True)
    target_df = at_risk_cust if "🚨" in choice else (loyal_cust if "👑" in choice else active_cust)
    
    tbl = target_df.head(15)[['customerID', 'Customer_Name', 'Circle', 'Contract', 'tenure', 'MonthlyCharges_INR', 'Payment_Mode_India', 'Churn_Probability']].copy()
    tbl.columns = ['Account ID', 'Customer Name', 'Telecom Circle', 'Plan Type', 'Tenure (Mos)', 'Monthly Plan (₹)', 'Payment Method', 'Churn Risk']
    tbl['Monthly Plan (₹)'] = tbl['Monthly Plan (₹)'].apply(lambda x: f"₹{x:,.0f}")
    tbl['Tenure (Mos)'] = tbl['Tenure (Mos)'].apply(lambda x: f"{x} mos")
    tbl['Churn Risk'] = tbl['Churn Risk'].apply(lambda p: f"{p*100:.1f}%")
    st.dataframe(tbl, use_container_width=True, hide_index=True)

# ================= 2. PRODUCT POPULARITY =================
elif menu.startswith("2️⃣"):
    st.markdown('<div class="main-title">🛍️ Product Portfolio Analysis (Most & Least Purchased)</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Clear breakdown of Indian telecom services with highest subscriber penetration versus low-adoption add-ons.</div>', unsafe_allow_html=True)
    
    prods = {
        'Mobile Calling / SIM': (df['PhoneService'] == 'Yes').sum(),
        'High-Speed Fiber Broadband': (df['InternetService'] != 'No').sum(),
        'Family SIM Add-on': (df['MultipleLines'] == 'Yes').sum(),
        'OTT Cinema (Hotstar/JioCinema)': (df['StreamingMovies'] == 'Yes').sum(),
        'Live TV & Channels': (df['StreamingTV'] == 'Yes').sum(),
        'Cloud Backup (100 GB)': (df['OnlineBackup'] == 'Yes').sum(),
        'Device / Handset Insurance': (df['DeviceProtection'] == 'Yes').sum(),
        '24x7 Dedicated Tech Support': (df['TechSupport'] == 'Yes').sum(),
        'Cyber Security & Antivirus': (df['OnlineSecurity'] == 'Yes').sum()
    }
    pdf = pd.DataFrame(list(prods.items()), columns=['Product', 'Count']).sort_values('Count', ascending=True)
    pdf['Penetration'] = ((pdf['Count'] / len(df)) * 100).round(1)
    
    col_chart, col_kpi = st.columns([1.3, 1], gap="large")
    with col_chart:
        st.subheader("📊 Product Adoption Ranking")
        colors = ['#EF4444' if p < 30 else ('#F59E0B' if p < 45 else '#10B981') for p in pdf['Penetration']]
        fig = go.Figure(go.Bar(x=pdf['Penetration'], y=pdf['Product'], orientation='h', text=pdf['Penetration'].apply(lambda x: f"{x}%"), textposition='outside', marker_color=colors))
        fig.update_layout(height=450, margin=dict(t=10, b=20, l=10, r=20), xaxis=dict(range=[0, 105], title="Penetration (%)"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with col_kpi:
        st.subheader("💡 Strategic Insights:")
        st.success("**🏆 Top 2 Most Purchased:**<br>1. **Mobile Calling**: 90.3%<br>2. **Fiber Broadband**: 78.3%", icon="🏆")
        st.error("**⚠️ Top 2 Least Purchased (Untapped):**<br>1. **Cyber Security**: 28.7%<br>2. **Tech Support**: 29.0%<br>*Insight:* Subscribers with Tech Support cancel 65% less!", icon="⚠️")
        st.info("**🎯 Strategy:** Bundle free Tech Support into renewals to prevent churn.", icon="🎯")

# ================= 3. RETENTION OFFERS =================
elif menu.startswith("3️⃣"):
    st.markdown('<div class="main-title">🎁 Retention Offers for Churning Customers</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Targeted commercial promotions to stop at-risk subscribers from disconnecting.</div>', unsafe_allow_html=True)
    
    offers = [
        ("1. 🇮🇳 Bharat Annual Saver Pack", "Pay for 10 months, get 2 months free + Free Wi-Fi 6 Router (₹2,999 value).", "-52% churn", "card-red"),
        ("2. 🎬 Bollywood & Sports OTT Bonanza", "Free 1-Year Disney+ Hotstar, SonyLIV & Zee5 + 10% monthly discount.", "-38% churn", "card-amber"),
        ("3. 🛡️ VIP Priority Care & Support", "Dedicated Relationship Manager + guaranteed 4-hour home technician visit.", "-44% churn", "card-blue"),
        ("4. ⚡ UPI Auto-Pay Cashback", "₹200 instant cashback on PhonePe/GPay mandate + ₹50 recurring bill credit.", "-30% churn", "card-green")
    ]
    r1, r2 = st.columns(2)
    for i, (title, desc, impact, cclass) in enumerate(offers):
        with (r1 if i % 2 == 0 else r2):
            st.markdown(f'<div class="card {cclass}"><b>{title}</b><p style="margin:4px 0;">{desc}</p><span style="font-weight:700; color:#EF4444;">Expected Impact: {impact}</span></div>', unsafe_allow_html=True)
            
    st.markdown("---")
    st.subheader("📲 1-Click Retention Offer Dispatcher (WhatsApp / SMS):")
    c_sel1, c_sel2 = st.columns([1.2, 1])
    top_churn = at_risk_cust.head(10).copy()
    
    with c_sel1:
        cust_str = st.selectbox("Select Customer to Rescue:", [f"{r['customerID']} - {r['Customer_Name']} ({r['Circle']}, ₹{r['MonthlyCharges_INR']:.0f}/mo, Risk: {r['Churn_Probability']*100:.0f}%)" for _, r in top_churn.iterrows()])
        cur_c = top_churn[top_churn['customerID'] == cust_str.split(" - ")[0]].iloc[0]
        sel_offer = st.selectbox("Select Retention Offer:", [o[0] for o in offers])
        lang = st.radio("Language:", ["Hinglish", "English"], horizontal=True)
        
    with c_sel2:
        msg = f"नमस्ते {cur_c['Customer_Name']} जी! 🇮🇳\nBharat Telecom की तरफ से आपके लिए '{sel_offer}' उपलब्ध है! ऑफर क्लेम करने के लिए YES रिप्लाई करें।" if lang == "Hinglish" else f"Dear {cur_c['Customer_Name']},\nExclusive retention benefit from Bharat Telecom: {sel_offer}. Reply YES to activate."
        st.text_area("Ready Message Preview:", msg, height=130)
        if st.button("🚀 Send Offer via WhatsApp / SMS", type="primary", use_container_width=True):
            st.success(f"✅ Offer sent to {cur_c['Customer_Name']} (+91 98XXX XXXXX)!")

# ================= 4. LOYALTY REWARDS =================
elif menu.startswith("4️⃣"):
    st.markdown('<div class="main-title">👑 Privilege Rewards for Loyal Customers</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Keep high-value long-term champions delighted with club tier benefits.</div>', unsafe_allow_html=True)
    
    tiers = [
        ("🥈 Silver Circle (2-3 Yrs)", "Free 50 Mbps Speed Booster (30 days) + ₹250 Swiggy voucher.", "card-amber"),
        ("🥇 Gold Club (3-4 Yrs)", "Permanent +100 Mbps Speed Upgrade + Free Annual Hotstar Super.", "card-green"),
        ("💎 Platinum Diamond (4+ Yrs)", "₹1,000 Amazon Gift Card + 2 Free 5G Family Add-on SIMs.", "card-blue")
    ]
    tcols = st.columns(3)
    for idx, (tname, tdesc, tclass) in enumerate(tiers):
        with tcols[idx]: st.markdown(f'<div class="card {tclass}"><b>{tname}</b><p style="margin:4px 0;">{tdesc}</p></div>', unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader("🎁 Dispatch Milestone Loyalty Reward:")
    cl1, cl2 = st.columns([1.2, 1])
    top_loy = loyal_cust.head(10).copy()
    
    with cl1:
        loyal_str = st.selectbox("Select Loyal Champion:", [f"{r['customerID']} - {r['Customer_Name']} (Tenure: {r['tenure']} mos, ₹{r['MonthlyCharges_INR']:.0f}/mo)" for _, r in top_loy.iterrows()])
        cur_l = top_loy[top_loy['customerID'] == loyal_str.split(" - ")[0]].iloc[0]
        reward = st.selectbox("Reward to Issue:", ["🚀 Free 100 Mbps Speed Boost (3 Months)", "🎬 1-Year Free Disney+ Hotstar", "🎁 ₹1,000 Amazon Gift Card", "📱 Free Family SIM Card"])
        
    with cl2:
        l_msg = f"बधाई हो {cur_l['Customer_Name']} जी! 💐\nBharat Telecom के साथ {cur_l['tenure']} महीनों के भरोसे के लिए हम आपको भेंट करते हैं: {reward}!"
        st.text_area("Greeting Message:", l_msg, height=130)
        if st.button("🎖️ Issue Reward & Notify Customer", type="primary", use_container_width=True):
            st.success(f"🎉 Reward issued to {cur_l['Customer_Name']}!")

# ================= 5. INSTANT LOOKUP & SIMULATOR =================
elif menu.startswith("5️⃣"):
    st.markdown('<div class="main-title">🔮 Instant Customer Risk & Reward Lookup</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Search or simulate any subscriber to get their churn probability score and prescriptions.</div>', unsafe_allow_html=True)
    
    col_in, col_out = st.columns([1.1, 1], gap="large")
    with col_in:
        s_name = st.text_input("Customer Name", "Rajesh Sharma")
        s_circle = st.selectbox("Telecom Circle", ["Mumbai", "Delhi NCR", "Bengaluru", "Hyderabad", "Pune", "Chennai", "Kolkata"])
        ci1, ci2 = st.columns(2)
        with ci1:
            s_contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            s_tenure = st.slider("Tenure (Months)", 1, 72, 6)
        with ci2:
            s_internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            s_tech = st.selectbox("Has Tech Support?", ["No", "Yes"])
        s_pay = st.selectbox("Payment Method", ["UPI (PhonePe / GPay)", "Cash / Cheque at Store", "Net Banking / NACH Auto-Debit", "Credit / Debit Card Auto-Pay"])
        s_charges = st.slider("Monthly Bill (₹ INR)", 399.0, 2499.0, 799.0, step=50.0)
        
    with col_out:
        rev_p = {'UPI (PhonePe / GPay)': 'Electronic check', 'Cash / Cheque at Store': 'Mailed check', 'Net Banking / NACH Auto-Debit': 'Bank transfer (automatic)', 'Credit / Debit Card Auto-Pay': 'Credit card (automatic)'}
        in_df = pd.DataFrame([{
            'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'No', 'tenure': s_tenure,
            'PhoneService': 'Yes', 'MultipleLines': 'No', 'InternetService': s_internet, 'OnlineSecurity': 'No',
            'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': s_tech, 'StreamingTV': 'Yes',
            'StreamingMovies': 'Yes', 'Contract': s_contract, 'PaperlessBilling': 'Yes', 'PaymentMethod': rev_p[s_pay],
            'MonthlyCharges': s_charges / 15.0, 'TotalCharges': (s_charges / 15.0) * s_tenure
        }])
        prob = pipeline.predict_proba(in_df)[0][1]
        pct = prob * 100
        
        g_color = "#EF4444" if prob >= 0.55 else ("#F59E0B" if prob >= 0.30 else "#10B981")
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=round(pct, 1), number={'suffix': "%", 'font': {'size': 38, 'color': g_color}},
            title={'text': "Predicted Churn Hazard", 'font': {'size': 18}},
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': g_color}, 'steps': [
                {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.2)'},
                {'range': [30, 55], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [55, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
            ]}
        ))
        fig_g.update_layout(height=230, margin=dict(t=30, b=10, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True)
        
        if prob >= 0.55:
            st.error(f"🚨 **High Churn Risk for {s_name} ({pct:.1f}%)**\n\n- 🎁 Offer **Bharat Annual Saver Pack** (2 months free + router).\n- 🛠️ Add **Free Dedicated Tech Support**.")
        elif s_tenure >= 24 and prob < 0.30:
            st.success(f"👑 **Loyal Champion: {s_name} ({pct:.1f}% risk)**\n\n- 🚀 Issue **100 Mbps Speed Boost** or **Annual Hotstar Pass**.\n- 🤝 Offer Family SIM add-on.")
        else:
            st.warning(f"⚖️ **Moderate / Stable: {s_name} ({pct:.1f}% risk)**\n\n- ⚡ Recommend **UPI Auto-Pay with ₹100 cashback**.")
