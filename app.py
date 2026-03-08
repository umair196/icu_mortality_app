import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="ICU Mortality Prediction Dashboard",
    page_icon="🩺",
    layout="wide"
)

MODEL_PATH = Path("model/icu_mortality_best_model.pkl")
RESULTS_PATH = Path("model/model_results.csv")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f0f9ff 0%, #eef2ff 45%, #fdf2f8 100%);
    }

    .hero {
        padding: 28px 30px;
        border-radius: 22px;
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 50%, #7c3aed 100%);
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.18);
        margin-bottom: 18px;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.3rem;
        font-weight: 800;
    }

    .hero p {
        margin-top: 8px;
        margin-bottom: 0;
        font-size: 1rem;
        color: #e2e8f0;
    }

    .section-card {
        background: rgba(255,255,255,0.88);
        backdrop-filter: blur(10px);
        padding: 22px;
        border-radius: 20px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        margin-bottom: 18px;
        border: 1px solid rgba(255,255,255,0.55);
    }

    .metric-card-blue {
        background: linear-gradient(135deg, #dbeafe, #bfdbfe);
        padding: 18px;
        border-radius: 18px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(59,130,246,0.18);
    }

    .metric-card-purple {
        background: linear-gradient(135deg, #ede9fe, #ddd6fe);
        padding: 18px;
        border-radius: 18px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(124,58,237,0.18);
    }

    .metric-card-pink {
        background: linear-gradient(135deg, #fce7f3, #fbcfe8);
        padding: 18px;
        border-radius: 18px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(236,72,153,0.18);
    }

    .metric-card-green {
        background: linear-gradient(135deg, #dcfce7, #bbf7d0);
        padding: 18px;
        border-radius: 18px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(34,197,94,0.18);
    }

    .metric-title {
        font-size: 0.95rem;
        color: #334155;
        font-weight: 600;
        margin-bottom: 6px;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0f172a;
    }

    .risk-high {
        background: linear-gradient(135deg, #fee2e2, #fecaca);
        color: #991b1b;
        padding: 16px;
        border-radius: 16px;
        font-size: 18px;
        font-weight: 700;
        border-left: 8px solid #dc2626;
    }

    .risk-medium {
        background: linear-gradient(135deg, #fef3c7, #fde68a);
        color: #92400e;
        padding: 16px;
        border-radius: 16px;
        font-size: 18px;
        font-weight: 700;
        border-left: 8px solid #f59e0b;
    }

    .risk-low {
        background: linear-gradient(135deg, #dcfce7, #bbf7d0);
        color: #166534;
        padding: 16px;
        border-radius: 16px;
        font-size: 18px;
        font-weight: 700;
        border-left: 8px solid #16a34a;
    }

    .small-note {
        color: #475569;
        font-size: 0.92rem;
    }

    .footer-box {
        text-align: center;
        padding: 14px;
        color: #334155;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🩺 ICU Mortality Prediction Dashboard</h1>
    <p>Advanced healthcare analytics app for estimating in-hospital mortality risk from ICU patient severity indicators.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Model file not found. Run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

results_df = None
if RESULTS_PATH.exists():
    results_df = pd.read_csv(RESULTS_PATH)

# Sidebar
st.sidebar.markdown("## 🧾 Patient Clinical Inputs")
st.sidebar.write("Adjust the patient values below and click **Predict Mortality Risk**.")

saps = st.sidebar.slider("SAPS_I", min_value=0.0, max_value=50.0, value=15.0, step=1.0)
sofa = st.sidebar.slider("SOFA", min_value=0.0, max_value=30.0, value=6.0, step=1.0)
length_of_stay = st.sidebar.slider("Length_of_stay", min_value=0.0, max_value=200.0, value=8.0, step=1.0)
survival = st.sidebar.slider("Survival", min_value=0.0, max_value=2500.0, value=50.0, step=1.0)

predict_btn = st.sidebar.button("🚨 Predict Mortality Risk", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📘 Feature Guide")
st.sidebar.markdown("""
- **SAPS_I**: severity score  
- **SOFA**: organ failure score  
- **Length_of_stay**: ICU stay duration  
- **Survival**: survival-related duration field from dataset
""")

left, right = st.columns([1.25, 1])

with left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Patient Snapshot")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card-blue">
            <div class="metric-title">SAPS_I</div>
            <div class="metric-value">{saps:.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card-purple">
            <div class="metric-title">SOFA</div>
            <div class="metric-value">{sofa:.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card-pink">
            <div class="metric-title">Length_of_stay</div>
            <div class="metric-value">{length_of_stay:.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card-green">
            <div class="metric-title">Survival</div>
            <div class="metric-value">{survival:.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    input_df = pd.DataFrame([{
        "SAPS_I": saps,
        "SOFA": sofa,
        "Length_of_stay": length_of_stay,
        "Survival": survival
    }])

    if predict_btn:
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", "High Risk (1)" if pred == 1 else "Low Risk (0)")
        m2.metric("Mortality Probability", f"{prob:.2%}")
        m3.metric("Risk Score", f"{prob*100:.1f}/100")

        st.markdown("### Risk Gauge")
        st.progress(float(prob))

        if prob >= 0.70:
            st.markdown(
                f'<div class="risk-high">🔴 High mortality risk detected — probability: {prob:.2%}</div>',
                unsafe_allow_html=True
            )
        elif prob >= 0.40:
            st.markdown(
                f'<div class="risk-medium">🟠 Moderate mortality risk detected — probability: {prob:.2%}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="risk-low">🟢 Lower mortality risk detected — probability: {prob:.2%}</div>',
                unsafe_allow_html=True
            )

        st.markdown(
            '<p class="small-note">This prediction is generated by the trained machine learning model and should be treated as an analytical estimate, not a clinical decision.</p>',
            unsafe_allow_html=True
        )
    else:
        st.info("Use the sidebar and click **Predict Mortality Risk** to see the result.")

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Bulk Prediction")
    st.write("Upload a CSV file with columns: `SAPS_I`, `SOFA`, `Length_of_stay`, `Survival`")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        bulk_df = pd.read_csv(uploaded_file)

        required_cols = ["SAPS_I", "SOFA", "Length_of_stay", "Survival"]
        missing_cols = [col for col in required_cols if col not in bulk_df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            preds = model.predict(bulk_df[required_cols])
            probs = model.predict_proba(bulk_df[required_cols])[:, 1]

            result_df = bulk_df.copy()
            result_df["predicted_class"] = preds
            result_df["mortality_probability"] = probs

            st.success("Bulk prediction completed successfully.")
            st.dataframe(result_df.head(20), use_container_width=True)

            st.download_button(
                label="⬇ Download Predictions CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="icu_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Model Performance")

    if results_df is not None and not results_df.empty:
        st.dataframe(results_df, use_container_width=True)

        best_model = results_df.iloc[0]["Model"]
        best_auc = results_df.iloc[0]["ROC_AUC"]
        best_f1 = results_df.iloc[0]["F1"]

        a, b, c = st.columns(3)
        a.metric("Best Model", best_model)
        b.metric("Best ROC-AUC", f"{best_auc:.3f}")
        c.metric("Best F1", f"{best_f1:.3f}")

        st.markdown("### Performance Overview")
        perf_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
        st.bar_chart(results_df.set_index("Model")[perf_cols])
    else:
        st.info("model_results.csv not found. Run training first.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Project Highlights")
    st.markdown("""
- End-to-end ICU mortality prediction project  
- Trained on structured healthcare outcomes data  
- Includes preprocessing, model comparison, and deployment  
- Supports both single-patient and bulk predictions  
- Suitable for portfolio, GitHub, and LinkedIn showcase
""")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Expected CSV Format")
    sample_df = pd.DataFrame({
        "SAPS_I": [15, 22, 8],
        "SOFA": [6, 10, 2],
        "Length_of_stay": [8, 12, 5],
        "Survival": [50, 15, 300]
    })
    st.dataframe(sample_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<div class="footer-box">
    Built with Streamlit • ICU Mortality Prediction • Healthcare Machine Learning Dashboard
</div>
""", unsafe_allow_html=True)