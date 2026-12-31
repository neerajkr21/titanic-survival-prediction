import streamlit as st
import pandas as pd
import joblib

# 1. Load the saved model bundle
bundle = joblib.load("titanic_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

# 2. Page header
st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details below to predict whether they would survive the Titanic disaster.")

# 3. User input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3], index=2)
        sex = st.selectbox("Sex", ["female", "male"])
        age = st.number_input("Age", min_value=0.5, max_value=100.0, value=28.0, step=1.0)
        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"],
            format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x]
        )

    with col2:
        sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=10, value=0, step=1)
        fare = st.number_input("Ticket Fare (£)", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

    submitted = st.form_submit_button("Predict Survival")

# 4. Preprocess inputs and predict when submitted
if submitted:
    # Build single-row DataFrame matching Task 2 preprocessing
    input_data = pd.DataFrame([{
        "Pclass": pclass,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Sex_male": 1 if sex == "male" else 0,
        "Embarked_Q": 1 if embarked == "Q" else 0,
        "Embarked_S": 1 if embarked == "S" else 0,
    }])

    # Ensure exact column order and scale numerical features
    input_data = input_data.reindex(columns=feature_columns, fill_value=0)
    num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    input_data[num_cols] = scaler.transform(input_data[num_cols])

    # Make prediction and get probability
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    if prediction == 1:
        st.success(f"**Prediction: Survived (1)** — Survival Probability: **{probability * 100:.1f}%**")
    else:
        st.error(f"**Prediction: Did Not Survive (0)** — Survival Probability: **{probability * 100:.1f}%**")
