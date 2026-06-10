import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (roc_curve, auc, confusion_matrix,
                              classification_report, precision_recall_curve)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Credit Risk Model", page_icon="🏧", layout="wide")
st.title("🏧 Credit Risk Model")
st.markdown("PD (Probability of Default) modelling with Logistic Regression, Random Forest, and Gradient Boosting. Upload real loan data or use realistic simulated data.")

with st.sidebar:
    st.header("Data Source")
    data_source = st.radio("Choose Source", ["📊 Simulated", "📁 Upload CSV"])

    if data_source == "📁 Upload CSV":
        uploaded = st.file_uploader("Upload Loan Data CSV", type=["csv"])
        st.caption("Must include 'Default' column (0/1) and numeric features")

    st.header("Simulation Parameters")
    n_samples     = st.slider("Sample Size",     500, 10000, 3000, 500)
    default_rate  = st.slider("Default Rate (%)", 5, 40, 15) / 100
    seed          = st.number_input("Seed", value=42)

    st.header("Model Selection")
    models_sel    = st.multiselect("Models", ["Logistic Regression","Random Forest","Gradient Boosting"],
                                    default=["Logistic Regression","Random Forest"])
    test_size     = st.slider("Test Set (%)", 10, 40, 20) / 100
    cv_folds      = st.slider("CV Folds", 3, 10, 5)

    st.header("Scoring")
    woe_feature   = st.selectbox("WoE Feature to Display", ["credit_score","dti_ratio","loan_amount"])

@st.cache_data
def simulate_loan_data(n, dr, seed):
    np.random.seed(seed)
    n_def = int(n * dr)
    n_gd  = n - n_def

    def gen(n_, is_bad):
        cs  = np.random.normal(550 if is_bad else 700, 80, n_)
        dti = np.random.normal(0.45 if is_bad else 0.25, 0.1, n_).clip(0.05, 0.9)
        inc = np.random.normal(40000 if is_bad else 75000, 20000, n_).clip(15000, 300000)
        la  = np.random.normal(18000 if is_bad else 12000, 6000, n_).clip(1000, 60000)
        ten = np.random.choice([12,24,36,48,60], n_)
        emp = np.random.randint(0, 15, n_)
        mis = np.random.randint(0, 5 if is_bad else 2, n_)
        hom = np.random.choice([0,1], n_, p=[0.6,0.4] if is_bad else [0.3,0.7])
        return pd.DataFrame({
            "credit_score":    cs,
            "dti_ratio":       dti,
            "annual_income":   inc,
            "loan_amount":     la,
            "loan_term":       ten,
            "employment_years":emp,
            "missed_payments": mis,
            "homeowner":       hom,
            "Default":         int(is_bad)
        })

    df = pd.concat([gen(n_def, True), gen(n_gd, False)]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df

# ── Load data ─────────────────────────────────────────────────────────────────
if data_source == "📁 Upload CSV":
    if uploaded is None:
        st.info("Upload a loan CSV to continue"); st.stop()
    df = pd.read_csv(uploaded)
    df.columns = [c.strip() for c in df.columns]
    if "Default" not in df.columns:
        st.error("CSV must have a 'Default' column (0/1)"); st.stop()
    df = df.select_dtypes(include=[np.number]).dropna()
    st.success(f"Loaded **{len(df)}** rows | Default rate: **{df['Default'].mean()*100:.1f}%**")
else:
    df = simulate_loan_data(int(n_samples), default_rate, int(seed))
    st.success(f"Simulated **{len(df)}** loans | Default rate: **{df['Default'].mean()*100:.1f}%**")

features = [c for c in df.columns if c != "Default"]
X = df[features].values
y = df["Default"].values
scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=test_size,
                                            random_state=42, stratify=y)

MODEL_MAP = {
    "Logistic Regression":  LogisticRegression(max_iter=1000),
    "Random Forest":        RandomForestClassifier(n_estimators=150, random_state=42),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=150, random_state=42),
}

c1, c2, c3 = st.columns(3)
c1.metric("Total Samples",   len(df))
c2.metric("Default Rate",    f"{y.mean()*100:.1f}%")
c3.metric("Features",        len(features))

tab1, tab2, tab3, tab4 = st.tabs(["📊 EDA", "🔵 ROC / PR Curves",
                                    "🌲 Feature Importance", "📋 Metrics & Report"])

with tab1:
    fig = make_subplots(rows=2, cols=3,
                        subplot_titles=["Credit Score","DTI Ratio","Annual Income",
                                        "Loan Amount","Missed Payments","Homeowner"])
    pairs = [("credit_score",1,1),("dti_ratio",1,2),("annual_income",1,3),
             ("loan_amount",2,1),("missed_payments",2,2),("homeowner",2,3)]
    COLORS_EDA = {"0":"#4FC3F7","1":"#F44336"}
    for (feat, r, c_) in pairs:
        if feat not in df.columns: continue
        for label, color in COLORS_EDA.items():
            sub = df[df["Default"]==int(label)][feat]
            fig.add_trace(go.Histogram(x=sub, name=f"Default={label}",
                                        marker_color=color, opacity=0.6,
                                        showlegend=(r==1 and c_==1)), r, c_)
    fig.update_layout(template="plotly_dark", height=520, barmode="overlay",
                      title="Feature Distributions by Default Status")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = make_subplots(rows=1, cols=2,
                          subplot_titles=["ROC Curves","Precision-Recall Curves"])
    COLORS_M = ["#4FC3F7","#81C784","#FFB74D"]
    cv_rows = []
    for i, mname in enumerate(models_sel):
        mdl = MODEL_MAP[mname]
        mdl.fit(X_tr, y_tr)
        probs = mdl.predict_proba(X_te)[:,1]
        fpr, tpr, _ = roc_curve(y_te, probs)
        roc_auc = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(y_te, probs)
        pr_auc  = auc(rec, prec)
        cv_sc   = cross_val_score(MODEL_MAP[mname], X_sc, y, cv=cv_folds, scoring="roc_auc")
        fig2.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                   name=f"{mname} (AUC={roc_auc:.3f})",
                                   line=dict(color=COLORS_M[i])), 1, 1)
        fig2.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                                   name=f"{mname} (PR-AUC={pr_auc:.3f})",
                                   line=dict(color=COLORS_M[i], dash="dash"),
                                   showlegend=False), 1, 2)
        cv_rows.append({"Model": mname, "CV AUC Mean": cv_sc.mean(), "CV AUC Std": cv_sc.std()})
    fig2.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                               line=dict(color="white", dash="dot"),
                               name="Random", showlegend=False), 1, 1)
    fig2.update_layout(template="plotly_dark", height=440)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader(f"{cv_folds}-Fold Cross-Validated AUC")
    st.dataframe(pd.DataFrame(cv_rows).set_index("Model").style.format("{:.4f}"),
                 use_container_width=True)

with tab3:
    feat_frames = []
    for mname in models_sel:
        mdl = MODEL_MAP[mname]
        mdl.fit(X_tr, y_tr)
        if hasattr(mdl, "feature_importances_"):
            imp = mdl.feature_importances_
        elif hasattr(mdl, "coef_"):
            imp = np.abs(mdl.coef_[0])
        else:
            continue
        feat_frames.append(pd.Series(imp, index=features, name=mname))

    if feat_frames:
        fi_df = pd.concat(feat_frames, axis=1)
        fig3  = go.Figure()
        COLORS_FI = ["#4FC3F7","#81C784","#FFB74D"]
        for i, col in enumerate(fi_df.columns):
            sorted_idx = fi_df[col].sort_values(ascending=True).index
            fig3.add_trace(go.Bar(
                x=fi_df.loc[sorted_idx, col],
                y=sorted_idx,
                orientation="h",
                name=col,
                marker_color=COLORS_FI[i],
                opacity=0.8))
        fig3.update_layout(template="plotly_dark", height=420, barmode="group",
                           title="Feature Importance Comparison",
                           xaxis_title="Importance Score")
        st.plotly_chart(fig3, use_container_width=True)

with tab4:
    for mname in models_sel:
        mdl = MODEL_MAP[mname]
        mdl.fit(X_tr, y_tr)
        y_pred = mdl.predict(X_te)
        probs  = mdl.predict_proba(X_te)[:,1]
        cm     = confusion_matrix(y_te, y_pred)
        report = classification_report(y_te, y_pred, output_dict=True)

        st.subheader(f"🔷 {mname}")
        col1, col2 = st.columns(2)
        with col1:
            fig_cm = go.Figure(go.Heatmap(
                z=cm, x=["Pred 0","Pred 1"], y=["True 0","True 1"],
                colorscale="Blues",
                text=cm, texttemplate="%{text}"))
            fig_cm.update_layout(template="plotly_dark", height=280,
                                  title="Confusion Matrix")
            st.plotly_chart(fig_cm, use_container_width=True)
        with col2:
            rpt_df = pd.DataFrame(report).T.drop("support", axis=1, errors="ignore")
            st.dataframe(rpt_df.style.format("{:.3f}").background_gradient(
                cmap="RdYlGn"), use_container_width=True)
        st.divider()