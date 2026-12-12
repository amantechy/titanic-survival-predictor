
import streamlit as st
import pandas as pd
import joblib

# Feature order must match Project 4
FEATURES = ['pclass', 'sex', 'age', 'fare']


# Load model only once
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Application title
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details to predict "
    "the estimated chance of survival."
)

st.divider()

# User inputs
pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Fare Paid",
    min_value=0,
    max_value=500,
    value=30
)

st.divider()

# Prediction button
if st.button("Predict Survival", type="primary"):

    try:
        # Load trained model
        model = load_model()

        # Convert sex into numerical format
        sex_value = 1 if sex == "Female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Predict survival probability
        probabilities = model.predict_proba(input_data)[0]

        # Get probability of survival (class 1)
        survival_probability = probabilities[
            list(model.classes_).index(1)
        ]

        # Display prediction
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Chance of Survival",
            f"{survival_probability:.2%}"
        )

        if survival_probability >= 0.5:
            st.success("The model predicts survival.")
        else:
            st.warning("The model predicts non-survival.")

        # Show probability chart
        st.progress(float(survival_probability))

    except FileNotFoundError:
        st.error(
            "Model file is missing. "
            "Please save model.joblib first."
        )

    except Exception as e:
        st.error(f"Prediction could not be completed: {e}")


# Educational disclaimer
st.divider()

st.caption(
    "This educational application uses a Decision Tree "
    "trained on the historical Titanic passenger dataset. "
    "Predictions are estimates, not historical certainty."
)
