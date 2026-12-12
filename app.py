
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"


st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)


st.title("🏠 House Price Prediction App")

st.write(
    "Enter the housing information below "
    "to predict the approximate median house value."
)


if not MODEL_PATH.exists():
    st.error("Model not found. Run python train_model.py first.")
    st.stop()


model = joblib.load(MODEL_PATH)


st.subheader("Enter House Information")


with st.form("house_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        med_inc = st.number_input(
            "Median Income (in $10,000 units)",
            min_value=0.5,
            max_value=15.0,
            value=3.5,
            step=0.1
        )

        house_age = st.number_input(
            "House Age",
            min_value=1.0,
            max_value=52.0,
            value=20.0
        )

        ave_rooms = st.number_input(
            "Average Rooms",
            min_value=1.0,
            max_value=20.0,
            value=5.0
        )

        ave_bedrms = st.number_input(
            "Average Bedrooms",
            min_value=0.5,
            max_value=5.0,
            value=1.0
        )

    with col2:

        population = st.number_input(
            "Population",
            min_value=3.0,
            value=1000.0
        )

        ave_occup = st.number_input(
            "Average Occupancy",
            min_value=1.0,
            max_value=20.0,
            value=3.0
        )

        latitude = st.number_input(
            "Latitude",
            min_value=32.0,
            max_value=42.0,
            value=34.05
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-124.0,
            max_value=-114.0,
            value=-118.25
        )


    submit = st.form_submit_button(
        "Predict House Price"
    )


if submit:

    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    prediction = model.predict(input_data)[0]

    predicted_price = prediction * 100000

    st.success("Prediction completed!")

    st.metric(
        "Predicted Median House Value",
        f"${predicted_price:,.0f}"
    )

    st.info(
        "This is an approximate area-level prediction, "
        "not an individual property valuation."
    )


st.divider()

st.caption(
    "Built using Python, Pandas, Scikit-learn and Streamlit."
)
