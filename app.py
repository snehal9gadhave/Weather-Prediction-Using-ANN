
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

st.set_page_config(
    page_title="Weather Prediction Using ANN",
    page_icon="🌦️",
    layout="centered"
)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("weather_ann_model.keras")
    preprocessor = joblib.load("weather_preprocessor.pkl")
    return model, preprocessor

st.title("🌦️ Weather Prediction Using ANN")

st.write(
    "Enter weather details to predict the maximum temperature."
)

try:
    model, preprocessor = load_model()

    st.subheader("Enter Weather Parameters")

    precipitation = st.number_input(
        "Precipitation",
        min_value=0.0,
        value=0.0
    )

    temp_min = st.number_input(
        "Minimum Temperature",
        value=5.0
    )

    wind = st.number_input(
        "Wind Speed",
        min_value=0.0,
        value=3.0
    )

    weather = st.selectbox(
        "Weather Condition",
        ["drizzle", "rain", "sun", "snow", "fog"]
    )

    if st.button("Predict Maximum Temperature"):

        input_data = pd.DataFrame({
            "precipitation": [precipitation],
            "temp_min": [temp_min],
            "wind": [wind],
            "weather": [weather]
        })

        processed_data = preprocessor.transform(input_data)

        prediction = model.predict(
            processed_data,
            verbose=0
        )

        st.success(
            f"Predicted Maximum Temperature: {prediction[0][0]:.2f} °C"
        )

        st.info(
            "This is an educational prediction based on the trained dataset, "
            "not an official weather forecast."
        )

except Exception as e:
    st.error(f"Error loading model: {e}")
from google.colab import files

files.download("app.py")



