import streamlit as st
import joblib
import pandas as pd

# Load YOUR model
model = joblib.load("random_forest_model.joblib")
cols = joblib.load("columns.joblib")

# ---------------- HEADER ----------------
col1, col2 = st.columns([1, 4])

with col1:
    st.image("star_health_logo.png", width=120)

with col2:
    st.markdown(
        """
        <h3 style='margin-bottom:0;'>Star Health Insurance Amount Prediction App</h3>
        """,
        unsafe_allow_html=True
    )

# ---------------- INPUT ----------------

age = st.number_input("Enter your age:", min_value=1, max_value=80, step=1, value=25)

st.write("Enter your height:")
col4, col5 = st.columns(2)

with col4:
    feet = st.number_input("Feet", min_value=3, max_value=7, step=1, value=5)

with col5:
    inches = st.number_input("Inches", min_value=0, max_value=11, value=6, step=1)

height = (feet * 0.3048) + (inches * 0.0254)

weight = st.number_input("Enter weight in kg", min_value=10, max_value=200, value=60)

bmi = weight / (height ** 2)
st.write(f"YOUR BMI is : {round(bmi,2)}")

children = st.slider("Number of children:", min_value=0, max_value=5, value=0, step=1)

sex = st.selectbox("Select gender:", ["male", "female"])
smoker = st.selectbox("Enter your smoking status:", ["yes", "no"])
region = st.selectbox("Select region:", ["northwest", "southeast", "southwest"])

# ---------------- PREDICTION ----------------

if st.button("Get Premium"):

    input_dict = {
        'age': age,
        'bmi': bmi,
        'children': children,
        'sex_male': 1 if sex == "male" else 0,
        'smoker_yes': 1 if smoker == "yes" else 0,
        'region_northwest': 1 if region == "northwest" else 0,
        'region_southeast': 1 if region == "southeast" else 0,
        'region_southwest': 1 if region == "southwest" else 0
    }

    input_df = pd.DataFrame([input_dict])[cols]

    prediction = model.predict(input_df)[0]

    st.markdown(f"### Your Premium is: ₹ {round(prediction, 2)}")