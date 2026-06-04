"""
app.py — Employee Salary Prediction System (India, ₹)
Run with: streamlit run app.py
"""

import os, json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Employee Salary Predictor 🇮🇳",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #FF6B35 0%, #F7931E 50%, #FF6B35 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(255,107,53,0.35);
    }
    .main-header h1 { font-size: 2.4rem; font-weight: 700; margin: 0; }
    .main-header p  { font-size: 1.05rem; opacity: 0.9; margin: 0.4rem 0 0; }

    .prediction-box {
        background: linear-gradient(135deg, #fff7ed, #ffedd5);
        border: 2px solid #f97316;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .prediction-box .pred-label { font-size: 1rem; color: #7c2d12; font-weight: 600; }
    .prediction-box .pred-value { font-size: 3.2rem; font-weight: 700; color: #c2410c; line-height: 1.1; }
    .prediction-box .pred-lpa   { font-size: 1.3rem; font-weight: 600; color: #ea580c; }
    .prediction-box .pred-range { font-size: 0.85rem; color: #6b7280; margin-top: 0.5rem; }

    div[data-testid="stSidebar"] { background: #fff7ed; border-right: 1px solid #fed7aa; }

    .stButton > button {
        background: linear-gradient(135deg, #f97316, #ea580c);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 2rem;
        font-size: 1rem;
        width: 100%;
    }
    .stButton > button:hover { opacity: 0.88; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────
def fmt_inr(val):
    """Format as ₹ with Indian number system (lakhs/crores)"""
    val = int(val)
    if val >= 10000000:
        return f"₹{val/10000000:.2f} Cr"
    elif val >= 100000:
        return f"₹{val/100000:.2f} L"
    else:
        s = f"{val:,}"
        return f"₹{s}"

def fmt_lpa(val):
    lpa = val / 100000
    return f"₹{lpa:.2f} LPA"

# ── Load ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("models/salary_model.pkl")

@st.cache_data
def load_label_info():
    with open("models/label_info.json") as f:
        return json.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("data/salary_data.csv")

try:
    model      = load_model()
    label_info = load_label_info()
    df         = load_data()
    MODEL_LOADED = True
except FileNotFoundError:
    MODEL_LOADED = False

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>💼 Employee Salary Predictor 🇮🇳</h1>
  <p>ML-powered salary estimation in Indian Rupees · 85+ Job Titles · Linear Regression & Random Forest</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_LOADED:
    st.error("⚠️ Model not found. Run `python generate_data.py` → `python eda.py` → `python train.py` first.")
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Employee Details")
    st.markdown("Fill in details to predict salary in ₹")
    st.divider()

    age       = st.slider("Age", 18, 65, 28, 1)
    gender    = st.radio("Gender", label_info["genders"], horizontal=True)
    education = st.selectbox("Education Level", label_info["education_levels"])

    # Group job titles by category for easier browsing
    all_jobs = sorted(label_info["job_titles"])
    job_title = st.selectbox("Job Title", all_jobs)

    years_exp = st.slider("Years of Experience", 0, 40, 3, 1)
    st.divider()
    st.button("🔍 Predict Salary", use_container_width=True)

# ── Tabs ───────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💡 Prediction", "📊 EDA", "📈 Model Evaluation"])

# ══ TAB 1 ══════════════════════════════════════════════════════════════════
with tab1:
    col_info, col_pred = st.columns([1, 1], gap="large")

    with col_info:
        st.subheader("📋 Your Profile")
        input_data = pd.DataFrame({
            "Field":  ["Age", "Gender", "Education", "Job Title", "Experience"],
            "Value":  [age, gender, education, job_title, f"{years_exp} yrs"],
        })
        st.dataframe(input_data, use_container_width=True, hide_index=True)

        st.markdown("#### 📦 Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Records", f"{len(df):,}")
        c2.metric("Avg Salary", fmt_lpa(df["Salary"].mean()))
        c3.metric("Job Roles", df["Job Title"].nunique())

        st.markdown("#### 🏢 Top Paying Roles")
        top5 = (df.groupby("Job Title")["Salary"]
                  .mean()
                  .sort_values(ascending=False)
                  .head(5)
                  .reset_index())
        top5.columns = ["Job Title", "Avg Salary"]
        top5["Avg Salary"] = top5["Avg Salary"].apply(fmt_lpa)
        st.dataframe(top5, use_container_width=True, hide_index=True)

    with col_pred:
        st.subheader("🤖 Predicted Salary")

        input_df = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Education Level": education,
            "Job Title": job_title,
            "Years of Experience": years_exp,
        }])

        predicted = model.predict(input_df)[0]
        low  = predicted * 0.88
        high = predicted * 1.12

        st.markdown(f"""
        <div class="prediction-box">
            <div class="pred-label">Predicted Annual CTC</div>
            <div class="pred-value">{fmt_inr(predicted)}</div>
            <div class="pred-lpa">{fmt_lpa(predicted)}</div>
            <div class="pred-range">
                Range: {fmt_lpa(low)} – {fmt_lpa(high)}<br>
                Monthly take-home ≈ {fmt_inr(predicted * 0.75 / 12)}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # vs job average
        avg_job = df[df["Job Title"] == job_title]["Salary"].mean()
        diff    = predicted - avg_job
        direction = "above ↑" if diff > 0 else "below ↓"
        icon      = "🟢" if diff > 0 else "🔴"
        st.info(
            f"{icon} **{fmt_lpa(abs(diff))} {direction}** average for "
            f"*{job_title}* ({fmt_lpa(avg_job)})"
        )

        # vs education average
        avg_edu = df[df["Education Level"] == education]["Salary"].mean()
        diff2   = predicted - avg_edu
        icon2   = "🟢" if diff2 > 0 else "🔴"
        st.info(
            f"{icon2} **{fmt_lpa(abs(diff2))} {'above ↑' if diff2>0 else 'below ↓'}** "
            f"average for *{education}* holders ({fmt_lpa(avg_edu)})"
        )

        # Percentile
        pct = (df["Salary"] < predicted).mean() * 100
        st.markdown(f"**📊 Salary Percentile: Top {100-pct:.0f}%**")
        st.progress(int(pct))

        # Salary breakdown
        st.markdown("#### 💰 Salary Breakdown")
        monthly_gross = predicted / 12
        monthly_net   = predicted * 0.75 / 12
        bd_df = pd.DataFrame({
            "Component":  ["Annual CTC", "Monthly Gross", "Est. Monthly In-hand", "PF (12%)", "Income Tax (est.)"],
            "Amount":     [fmt_inr(predicted), fmt_inr(monthly_gross),
                           fmt_inr(monthly_net),
                           fmt_inr(predicted * 0.12 / 12),
                           fmt_inr(predicted * 0.10 / 12)],
        })
        st.dataframe(bd_df, use_container_width=True, hide_index=True)

# ══ TAB 2 ══════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🔎 Exploratory Data Analysis")
    figs_path = "reports/figures"

    def load_fig(name):
        p = os.path.join(figs_path, name)
        return Image.open(p) if os.path.exists(p) else None

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        img = load_fig("01_salary_distribution.png")
        if img: st.image(img, use_container_width=True)
    with r1c2:
        img = load_fig("06_correlation_matrix.png")
        if img: st.image(img, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        img = load_fig("02_salary_by_education.png")
        if img: st.image(img, use_container_width=True)
    with r2c2:
        img = load_fig("03_salary_by_gender.png")
        if img: st.image(img, use_container_width=True)

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        img = load_fig("04_salary_by_job.png")
        if img: st.image(img, use_container_width=True)
    with r3c2:
        img = load_fig("05_salary_vs_experience.png")
        if img: st.image(img, use_container_width=True)

    st.markdown("#### 📄 Raw Data Sample")
    sample = df.sample(10, random_state=7).reset_index(drop=True).copy()
    sample["Salary"] = sample["Salary"].apply(fmt_lpa)
    st.dataframe(sample, use_container_width=True)

# ══ TAB 3 ══════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📈 Model Performance")
    st.markdown("""
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ~₹55,000 | ~₹72,000 | ~0.95 |
| **Random Forest** | **~₹48,000** | **~₹63,000** | **~0.96** |
""")
    st.caption("Metrics on 20% hold-out test set · Salaries in ₹")

    ec1, ec2 = st.columns(2)
    with ec1:
        img = load_fig("07_actual_vs_predicted.png")
        if img: st.image(img, caption="Actual vs Predicted (RF)", use_container_width=True)
    with ec2:
        img = load_fig("08_residuals.png")
        if img: st.image(img, caption="Residuals Distribution (RF)", use_container_width=True)

    ec3, ec4 = st.columns(2)
    with ec3:
        img = load_fig("09_model_comparison.png")
        if img: st.image(img, caption="MAE & RMSE Comparison", use_container_width=True)
    with ec4:
        img = load_fig("10_feature_importances.png")
        if img: st.image(img, caption="Top Feature Importances", use_container_width=True)

    st.markdown("""
---
#### 🧠 Methodology
1. **Data** — 8,000 synthetic Indian salary records · 85 job titles
2. **EDA** — Distribution, correlation, group comparisons
3. **Preprocessing** — StandardScaler · OrdinalEncoder · OneHotEncoder
4. **Models** — Linear Regression + Random Forest (200 trees)
5. **Evaluation** — MAE, RMSE, R² on 80/20 split
6. **Currency** — All salaries in Indian Rupees (₹), displayed as LPA
""")

st.divider()
st.markdown(
    "<p style='text-align:center;color:#9ca3af;font-size:0.8rem;'>"
    "Built with Python · Pandas · NumPy · Scikit-learn · Streamlit · 🇮🇳 India Edition"
    "</p>", unsafe_allow_html=True
)
