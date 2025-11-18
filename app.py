import streamlit as st
import pickle
import numpy as np

# Load Models
model = pickle.load(open('model.pkl', 'rb'))
model2 = pickle.load(open('model2.pkl', 'rb'))

anemia_model = pickle.load(open('anemia_model.pkl', 'rb'))
anemia_model2 = pickle.load(open('anemia_model2.pkl', 'rb'))

chd_model = pickle.load(open('chd_model.pkl', 'rb'))
chd_model2 = pickle.load(open('chd_model2.pkl', 'rb'))


# ----------------------------------------------
# Parameter Ranges
# ----------------------------------------------
diabetes_param_ranges = {
    'Pregnancies': [0, 15],
    'Glucose': [60, 200],
    'Blood Pressure': [0, 150],
    'Skin Thickness': [0, 100],
    'Insulin': [0, 900],
    'BMI': [0, 70],
    'Diabetes Pedigree Function': [0, 3],
    'Age': [18, 90]
}

anemia_param_ranges = {
    'Gender (0=Female, 1=Male)': [0, 1],
    'Hemoglobin': [5, 20],
    'MCH': [10, 40],
    'MCHC': [15, 50],
    'MCV': [60, 110],
}

chd_param_ranges = {
    'Male (0/1)': [0, 1],
    'Age': [20, 90],
    'Education (1-4)': [1, 4],
    'Current Smoker (0/1)': [0, 1],
    'Cigarettes Per Day': [0, 50],
    'BP Medicines (0/1)': [0, 1],
    'Prevalent Stroke (0/1)': [0, 1],
    'Prevalent Hypertensive (0/1)': [0, 1],
    'Diabetes (0/1)': [0, 1],
    'Total Cholesterol': [0, 500],
    'Systolic BP': [80, 300],
    'Diastolic BP': [45, 200],
    'BMI': [0, 70],
    'Heart Rate': [0, 130],
    'Glucose': [0, 300],
}

# ----------------------------------------------
# APP START
# ----------------------------------------------

st.title("Medical Disease Prediction System")
st.write("Machine Learning-based predictions for **Diabetes, Anemia, and CHD**.")

option = st.sidebar.selectbox(
    "Choose Prediction Type",
    ["Diabetes", "Anemia", "CHD"]
)

# ------------------------------------------------------------
# 1️⃣ DIABETES PREDICTION
# ------------------------------------------------------------
if option == "Diabetes":
    st.header("Diabetes Prediction System")

    user_inputs = {}

    for param, range_ in diabetes_param_ranges.items():
        user_inputs[param] = st.number_input(
            f"{param} ({range_[0]} to {range_[1]})",
            min_value=range_[0],
            max_value=range_[1],
            step=0.1
        )

    if st.button("Predict Diabetes"):
        values = list(user_inputs.values())
        final = np.asarray(values).reshape(1, -1)

        std_data = model2.transform(final)
        prediction = model.predict(std_data)

        if prediction[0] == 1:
            st.error("⚠️ Person is Diabetic.")
        else:
            st.success("✅ Person is Non-Diabetic.")

# ------------------------------------------------------------
# 2️⃣ ANEMIA PREDICTION
# ------------------------------------------------------------
elif option == "Anemia":
    st.header("Anemia Prediction System")

    user_inputs = {}

    for param, range_ in anemia_param_ranges.items():
        user_inputs[param] = st.number_input(
            f"{param} ({range_[0]} to {range_[1]})",
            min_value=float(range_[0]),
            max_value=float(range_[1]),
            step=0.1
        )

    if st.button("Predict Anemia"):
        values = list(user_inputs.values())
        final = np.asarray(values).reshape(1, -1)

        std_data = anemia_model2.transform(final)
        prediction = anemia_model.predict(std_data)

        if prediction[0] == 1:
            st.error("⚠️ Person is Anemic.")
        else:
            st.success("✅ Person is Not Anemic.")

# ------------------------------------------------------------
# 3️⃣ CHD PREDICTION
# ------------------------------------------------------------
elif option == "CHD":
    st.header("10-Year CHD Risk Prediction")

    user_inputs = {}

    for param, range_ in chd_param_ranges.items():
        user_inputs[param] = st.number_input(
            f"{param} ({range_[0]} to {range_[1]})",
            min_value=float(range_[0]),
            max_value=float(range_[1]),
            step=0.1
        )

    if st.button("Predict CHD Risk"):
        values = list(user_inputs.values())
        final = np.asarray(values).reshape(1, -1)

        std_data = chd_model2.transform(final)
        prediction = chd_model.predict(std_data)

        if prediction[0] == 1:
            st.error("⚠️ Person has a 10-year CHD risk.")
        else:
            st.success("✅ Person does NOT have a 10-year CHD risk.")
