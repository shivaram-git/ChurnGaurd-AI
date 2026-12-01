import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np

# Page configuration
st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/cleaned_churn.csv")

df = load_data()

# Sidebar
st.sidebar.title("🛡️ ChurnGuard AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Churn",
        "Bulk Prediction",
        "Model Insights"
    ]
)

if page == "Dashboard":

    st.title("Customer Analytics Dashboard")

    st.write(
        "Monitor customer retention and understand "
        "customer churn patterns."
    )

    # Calculate KPIs
    total_customers = len(df)
    churn_customers = (df["Churn"] == "Yes").sum()
    retained_customers = (df["Churn"] == "No").sum()
    churn_rate = (churn_customers / total_customers) * 100

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churn_customers:,}")
    col3.metric("Retained Customers", f"{retained_customers:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    # Churn distribution
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Churn Distribution")

        churn_counts = (
            df["Churn"]
            .value_counts()
            .reset_index()
        )

        churn_counts.columns = ["Churn", "Customers"]

        fig = px.pie(
            churn_counts,
            names="Churn",
            values="Customers",
            hole=0.5,
            title="Churn vs Retained Customers"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Churn by contract
    with col2:
        st.subheader("Churn by Contract Type")

        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Customer Churn Across Contract Types"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Tenure analysis
    st.subheader("Customer Tenure Analysis")

    fig = px.histogram(
        df,
        x="tenure",
        color="Churn",
        nbins=30,
        barmode="overlay",
        title="Customer Tenure Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Business insights
    st.subheader("Business Insights")

    churn_contract = (
        df[df["Churn"] == "Yes"]["Contract"]
        .value_counts()
    )

    if not churn_contract.empty:
        highest_churn_contract = churn_contract.idxmax()

        st.info(
            f"{highest_churn_contract} contracts have the "
            "highest number of churned customers."
        )

    st.success(
        f"The dataset contains {total_customers:,} customers "
        f"with an overall churn rate of {churn_rate:.2f}%."
    )


elif page == "Predict Churn":

    st.title("🔍 Individual Customer Churn Prediction")

    st.write(
        "Enter customer information to estimate "
        "the probability of customer churn."
    )

    # Load saved model and training feature names
    model = joblib.load("models/final_churn_model.pkl")
    model_features = joblib.load("models/model_features.pkl")

    with st.form("customer_prediction_form"):

        st.subheader("Customer Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen", [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            partner = st.selectbox(
                "Has Partner?", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?", ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

            phone_service = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Churn",
            use_container_width=True
        )

    if submitted:

        # Create customer data
        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        # Encode categorical values
        customer_encoded = pd.get_dummies(
            customer_data,
            drop_first=True,
            dtype=int
        )

        # Match the exact training feature columns
        customer_encoded = customer_encoded.reindex(
            columns=model_features,
            fill_value=0
        )

        # Predict churn probability
        churn_probability = model.predict_proba(
            customer_encoded
        )[0][1]

        prediction = int(churn_probability >= 0.50)

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Prediction Threshold",
                "50%"
            )

        st.progress(float(churn_probability))

        if prediction == 1:
            st.error(
                "⚠️ High Churn Risk: This customer "
                "is predicted to churn."
            )

            st.write(
                "Business suggestion: Consider a suitable "
                "retention offer or customer follow-up."
            )

        else:
            st.success(
                "✅ Low Churn Risk: This customer "
                "is predicted to stay."
            )

        st.caption(
            "This is a machine learning estimate, not a guarantee "
            "of future customer behavior."
        )


elif page == "Bulk Prediction":

    st.title("📂 Bulk Customer Churn Prediction")

    st.write(
        "Upload a customer CSV file to predict churn "
        "for multiple customers."
    )

    model = joblib.load("models/final_churn_model.pkl")
    model_features = joblib.load("models/model_features.pkl")

    st.info(
        "Upload a CSV with the same customer information "
        "columns used by the training dataset, excluding "
        "customerID and Churn."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        bulk_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Customer Data")
        st.write(f"Total records: {len(bulk_df)}")
        st.dataframe(bulk_df.head())

        required_columns = [
            "gender", "SeniorCitizen", "Partner", "Dependents",
            "tenure", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling",
            "PaymentMethod", "MonthlyCharges", "TotalCharges"
        ]

        missing = [
            col for col in required_columns
            if col not in bulk_df.columns
        ]

        if missing:
            st.error(f"Missing columns: {missing}")

        else:

            if st.button("Predict All Customers"):

                encoded = pd.get_dummies(
                    bulk_df[required_columns],
                    drop_first=True,
                    dtype=int
                )

                encoded = encoded.reindex(
                    columns=model_features,
                    fill_value=0
                )

                probabilities = model.predict_proba(encoded)[:, 1]

                predictions = (probabilities >= 0.50).astype(int)

                results = bulk_df.copy()

                results["Churn Probability (%)"] = (
                    probabilities * 100
                ).round(2)

                results["Predicted Churn"] = [
                    "Yes" if value == 1 else "No"
                    for value in predictions
                ]

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                churn_count = (predictions == 1).sum()
                safe_count = (predictions == 0).sum()

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Customers", len(results))
                col2.metric("Predicted Churn", churn_count)
                col3.metric("Predicted Retained", safe_count)

                csv = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Predictions CSV",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

elif page == "Model Insights":

    st.title("Model Insights")
    st.write("Compare machine learning models and understand customer churn factors.")

    # Load model comparison results
    comparison = pd.read_csv("models/final_model_comparison.csv")

    st.subheader("Model Performance Comparison")

    st.dataframe(comparison, use_container_width=True)

    # Compare model metrics
    metric_columns = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    available_metrics = [col for col in metric_columns if col in comparison.columns]

    if available_metrics:
        selected_metric = st.selectbox(
            "Select a performance metric",
            available_metrics
        )

        fig = px.bar(
            comparison,
            x="Model",
            y=selected_metric,
            color="Model",
            title=f"Model Comparison - {selected_metric}",
            text_auto=".3f"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    st.subheader("Important Churn Factors")

    model = joblib.load("models/final_churn_model.pkl")
    feature_names = joblib.load("models/model_features.pkl")

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    fig = px.bar(
        importance_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Features Influencing Model Predictions"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Feature importance shows which variables the Random Forest model "
        "uses most when making predictions. It does not prove causation."
    )