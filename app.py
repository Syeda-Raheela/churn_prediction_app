import json, joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from features import add_features

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
BASE = Path(__file__).parent

# ---------- Load saved files (cached so they load only once) ----------
@st.cache_resource
def load_model(file_name):
    return joblib.load(BASE / "models" / file_name)

@st.cache_data
def load_metrics():
    with open(BASE / "metrics.json") as f:
        return json.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "clean.csv")

M = load_metrics()

# ---------- Sidebar: page + model selection ----------
st.sidebar.title("📉 Churn Predictor")
page = st.sidebar.radio("Go to", ["🔮 Predict", "📊 Data Visualization", "🏆 Model Performance"])
choice = st.sidebar.selectbox("Choose model", list(M["model_files"].keys()))

model_path = BASE / "models" / M["model_files"][choice]
if not model_path.exists():
    st.error(f"Model file not found: {model_path.name}")
    st.stop()
model = load_model(M["model_files"][choice])

# =============================== PAGE 1: PREDICT ===============================
if page == "🔮 Predict":
    st.title("🔮 Will this customer leave?")
    st.caption("Enter the customer details and click **Predict**.")

    yn = ["No", "Yes"]
    net = ["No", "Yes", "No internet service"]

    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", yn)
            partner = st.selectbox("Partner", yn)
            dependents = st.selectbox("Dependents", yn)
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with c2:
            st.subheader("Services")
            phone = st.selectbox("Phone service", yn)
            lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", net)
            backup = st.selectbox("Online backup", net)
            protection = st.selectbox("Device protection", net)
        with c3:
            st.subheader("Support & Billing")
            tech = st.selectbox("Tech support", net)
            tv = st.selectbox("Streaming TV", net)
            movies = st.selectbox("Streaming movies", net)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", yn)
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                       "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 70.0)

        go = st.form_submit_button("🔮 Predict")

    if go:
        # Build one row with the same columns used in training
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": lines, "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
        }])

        # Same feature engineering as training, then predict
        prob = float(model.predict_proba(add_features(row))[0, 1])
        level = "High" if prob >= 0.6 else "Medium" if prob >= 0.35 else "Low"

        st.divider()
        a, b = st.columns([1, 2])
        a.metric("Churn probability", f"{prob:.1%}")
        a.metric("Risk level", level)
        if prob >= 0.5:
            b.error("⚠️ This customer is likely to CHURN (leave).")
        else:
            b.success("✅ This customer is likely to STAY.")
        b.progress(min(max(prob, 0.0), 1.0))

        # Simple risk factors for this customer
        st.subheader("Risk factors for this customer")
        flags = []
        if contract == "Month-to-month": flags.append("Month-to-month contract (no long commitment)")
        if tenure < 12: flags.append("New customer (less than 1 year)")
        if internet == "Fiber optic": flags.append("Fiber optic users churn more in this dataset")
        if payment == "Electronic check": flags.append("Pays by electronic check")
        if security == "No" and internet != "No": flags.append("No online security add-on")
        if tech == "No" and internet != "No": flags.append("No tech support add-on")
        for f in (flags or ["No major risk flags found"]):
            st.write("•", f)
        if prob >= 0.5:
            st.info("💡 Tip: offer a 1-2 year contract discount or a free tech support add-on.")

        st.subheader("Most important features for the model (overall)")
        st.bar_chart(pd.Series(M["feature_importance"]).head(5))

# ========================== PAGE 2: DATA VISUALIZATION ==========================
elif page == "📊 Data Visualization":
    st.title("📊 Data Visualization")
    data = load_data()

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots()
        sns.countplot(data=data, x="Churn", ax=ax)
        ax.set_title("Churn count (0 = Stay, 1 = Churn)")
        st.pyplot(fig)

        fig, ax = plt.subplots()
        sns.countplot(data=data, x="Contract", hue="Churn", ax=ax)
        ax.set_title("Churn by contract type")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots()
        sns.histplot(data=data, x="tenure", hue="Churn", bins=30, ax=ax)
        ax.set_title("Tenure vs churn")
        st.pyplot(fig)

        fig, ax = plt.subplots()
        sns.boxplot(data=data, x="Churn", y="MonthlyCharges", ax=ax)
        ax.set_title("Monthly charges vs churn")
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(data.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap")
    st.pyplot(fig)

# =========================== PAGE 3: MODEL PERFORMANCE ===========================
else:
    st.title("🏆 Model Performance")
    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    st.subheader("Model comparison (before tuning)")
    comp = pd.DataFrame(M["comparison"]).T[metric_cols].astype(float)
    st.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0))
    st.success(f"Best model: {M['best_model']}  |  Best parameters: {M['best_params']}")

    st.subheader("Before vs after tuning")
    ba = pd.DataFrame({"Before tuning": M["before_tuning"],
                       "After tuning": M["after_tuning"]}).loc[metric_cols].astype(float)
    st.dataframe(ba.style.format("{:.3f}"))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion matrix (final model)")
        fig, ax = plt.subplots()
        sns.heatmap(M["final"]["ConfusionMatrix"], annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
    with c2:
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(M["feature_importance"]).head(10))
