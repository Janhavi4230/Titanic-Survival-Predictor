import streamlit as st
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Page Config
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Title
st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival.")

# ---------------- USER INPUT ----------------

pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.selectbox("Gender", ["Male", "Female"])
sex = 1 if sex == "Male" else 0

age = st.number_input(
    "Age",
    min_value=0,
    max_value=100,
    value=25
)

sibsp = st.number_input(
    "Siblings/Spouses Aboard",
    min_value=0,
    max_value=10,
    value=0
)

parch = st.number_input(
    "Parents/Children Aboard",
    min_value=0,
    max_value=10,
    value=0
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    value=32.0
)

embarked = st.selectbox(
    "Embarked",
    ["Cherbourg", "Queenstown", "Southampton"]
)

# Encoding
if embarked == "Cherbourg":
    embarked = 0
elif embarked == "Queenstown":
    embarked = 1
else:
    embarked = 2

# ---------------- PREDICTION ----------------

if st.button("🚀 Predict Survival"):

    features = [[
        pclass,
        sex,
        age,
        sibsp,
        parch,
        fare,
        embarked
    ]]

    prediction = model.predict(features)
    probability = model.predict_proba(features)

    if prediction[0] == 1:

        st.balloons()

        st.success("🎉 Passenger Survived!")

        st.subheader(
            f"Survival Probability : {probability[0][1]*100:.2f}%"
        )

        st.progress(int(probability[0][1]*100))

    else:

        st.error("❌ Passenger Did Not Survive")

        st.subheader(
            f"Death Probability : {probability[0][0]*100:.2f}%"
        )

        st.progress(int(probability[0][0]*100))