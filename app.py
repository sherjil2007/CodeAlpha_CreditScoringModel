"""Streamlit dashboard for the educational credit scoring project."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from data_loader import load_data, TARGET
from predict import load_model, predict_applicant
ROOT=Path(__file__).parent; REPORTS=ROOT/'reports'
st.set_page_config(page_title="AI Credit Scoring", page_icon="💳", layout="wide")
st.title("💳 AI Credit Scoring & Risk Assessment System")
st.caption("CodeAlpha Machine Learning Internship · Task 1 · Educational demonstration only")
try:
    data=load_data(); model=load_model()
except Exception as exc:
    st.error(str(exc)); st.info("Run `python train_model.py` in the project folder to create the model."); st.stop()
summary_path=REPORTS/'training_summary.json'
summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
metrics_path=REPORTS/'model_metrics.csv'
metrics=pd.read_csv(metrics_path,index_col=0) if metrics_path.exists() else pd.DataFrame()
page=st.sidebar.radio("Navigate",["Home Dashboard","Dataset Explorer","Model Performance","Credit Risk Prediction","About Project"])
if page=="Home Dashboard":
    st.write("This demonstration uses applicant information to estimate credit-risk categories. Machine learning may support analysis, but predictions should never be treated as a final lending decision.")
    c1,c2,c3=st.columns(3); c1.metric("Dataset Records",len(data)); c2.metric("Input Features",data.shape[1]-1); c3.metric("Selected Model",summary.get('best_model','Train model first'))
    st.subheader("Dataset snapshot"); st.dataframe(data.head(8),use_container_width=True)
    if not metrics.empty: st.subheader("Model metrics"); st.dataframe(metrics.style.format("{:.3f}"),use_container_width=True)
    st.info("Dataset is synthetic sample data generated for demonstration. It is not real applicant or banking data.")
elif page=="Dataset Explorer":
    st.subheader("Explore the dataset"); st.write(f"Shape: **{data.shape[0]} rows × {data.shape[1]} columns**")
    st.dataframe(data, use_container_width=True)
    with st.expander("Summary statistics"): st.dataframe(data.describe(include='all').T, use_container_width=True)
    with st.expander("Column types and missing values"):
        st.dataframe(pd.DataFrame({'dtype':data.dtypes.astype(str),'missing':data.isna().sum()}),use_container_width=True)
    st.subheader("Credit risk distribution"); st.bar_chart(data[TARGET].value_counts())
    numeric=data.select_dtypes(include='number').columns.tolist()
    if numeric:
        selected=st.selectbox("Numerical feature to inspect",numeric); st.hist_chart(data[selected])
elif page=="Model Performance":
    st.subheader("Model comparison");
    if metrics.empty: st.warning("No report found. Train models first.")
    else:
        st.dataframe(metrics.style.format("{:.3f}"),use_container_width=True)
        st.caption("Models are selected by Bad-risk recall, then F1-score, then ROC-AUC. This prioritizes detecting risky cases, but it is not a policy recommendation.")
    for title,filename in [("Confusion Matrix","confusion_matrix.png"),("Accuracy Comparison","accuracy_comparison.png"),("ROC Curve","roc_curve.png"),("Feature Importance","feature_importance.png")]:
        p=REPORTS/filename
        if p.exists(): st.subheader(title); st.image(str(p),use_container_width=True)
        elif title=="Feature Importance": st.caption("Feature importance is available for selected tree-based models.")
elif page=="Credit Risk Prediction":
    st.subheader("Applicant assessment form"); st.caption("Enter sample applicant details. These fields match the model training dataset.")
    with st.form("prediction_form"):
        a,b,c=st.columns(3)
        age=a.number_input("Age",min_value=18,max_value=100,value=30)
        amount=b.number_input("Credit amount",min_value=1,value=5000,step=250)
        duration=c.number_input("Loan duration (months)",min_value=1,max_value=120,value=24)
        job=a.selectbox("Employment status",["Unemployed","Part-time","Full-time","Self-employed"])
        checking=b.selectbox("Checking account",["Low","Moderate","High"])
        savings=c.selectbox("Savings status",["Low","Moderate","High"])
        housing=a.selectbox("Housing",["Rent","Own","Other"])
        credits=b.number_input("Existing credits",min_value=0,max_value=20,value=1)
        purpose=c.selectbox("Loan purpose",["Car","Education","Business","Home improvement","Personal"])
        employment=a.selectbox("Employment duration",["<1 year","1-3 years","3-5 years","5+ years"])
        history=b.selectbox("Credit history",["Poor","Fair","Good","Excellent"])
        submitted=st.form_submit_button("Predict Credit Risk",type="primary")
    if submitted:
        record={'age':age,'credit_amount':amount,'loan_duration_months':duration,'employment_status':job,'checking_account':checking,'savings_status':savings,'housing':housing,'existing_credits':credits,'loan_purpose':purpose,'employment_duration':employment,'credit_history':history}
        try:
            pred,probs=predict_applicant(record,model)
            if pred=='Good': st.success("🟢 GOOD CREDIT RISK — model prediction")
            else: st.error("🔴 HIGH CREDIT RISK — model prediction")
            if probs:
                st.subheader("Estimated model probabilities"); st.bar_chart(pd.Series(probs).rename("Probability"))
                st.caption("These probabilities are model estimates from synthetic demonstration data—not guarantees or real credit advice.")
        except Exception as err: st.error(f"Prediction could not be completed: {err}")
else:
    st.subheader("About this project")
    st.markdown("**Objective:** demonstrate a supervised classification workflow for credit-risk categorization.\n\n**Algorithms:** Logistic Regression, Decision Tree, Random Forest.\n\n**Workflow:** data inspection → preprocessing → train/test split → model comparison → evaluation → model persistence → prediction app.\n\n**Libraries:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib.\n\n**Limitations:** synthetic dataset, possible bias, limited sample, no financial validation, no regulatory review, and model outputs can be inaccurate. Real financial systems require rigorous testing, security, fairness audits, and compliance. This project must not be used to approve or deny loans.")
st.divider(); st.caption("Developed as an educational internship project. Not financial advice or a lending decision tool.")
