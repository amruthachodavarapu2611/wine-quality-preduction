import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ------------------------------
# Page configuration
# ------------------------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# ------------------------------
# Background Image + CSS
# ------------------------------
st.markdown(
    """
    <style>
    /* Background image */
    .stApp {
    background-image: url('https://images.unsplash.com/photo-1510812431401-41d2bd2722f3');
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }

    h1, h2, h3 {
        color: #7b1e3a;
    }

    /* Button style */
    .stButton>button {
        background-color: #7b1e3a;
        color: white;
        border-radius: 8px;
    }

    /* Slider labels */
    label, .stSlider > label {
        color: white !important;
        font-weight: 600;
    }

    /* Slider value text */
    .stSlider span {
        color: black !important;
    }

    /* Number input & text */
    input {
        color: black !important;
    }

    /* Prediction alert text (for fallback) */
    [data-testid="stAlert"] {
        color: black !important;
        font-weight: 700;
    }
    [data-testid="stAlert"] p {
        color: black !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------
# Load saved model & scaler
# ------------------------------
scaler = pickle.load(open("scaler_model.sav", "rb"))
model = pickle.load(open("finalized_RFmodel.sav", "rb"))

# ------------------------------
# App title
# ------------------------------
st.title("🍷 Wine Quality Prediction")
st.write("Predict the **quality of red wine** using machine learning")

st.divider()

# ------------------------------
# User input section
# ------------------------------
st.subheader("Enter Wine Properties")

fixed_acidity = st.slider("Fixed Acidity", 4.0, 16.0, 7.5)
volatile_acidity = st.slider("Volatile Acidity", 0.1, 1.5, 0.7)
citric_acid = st.slider("Citric Acid", 0.0, 1.0, 0.3)
residual_sugar = st.slider("Residual Sugar (log)", 0.0, 3.0, 0.6)
chlorides = st.slider("Chlorides (log)", 0.0, 2.0, 0.9)
free_sulfur = st.slider("Free Sulfur Dioxide (log)", 0.0, 2.0, 0.6)
total_sulfur = st.slider("Total Sulfur Dioxide", 6.0, 300.0, 98.0)
density = st.slider("Density", 0.990, 1.005, 0.996)
ph = st.slider("pH", 2.5, 4.5, 3.3)
sulphates = st.slider("Sulphates (log)", 0.0, 3.0, 1.8)
alcohol = st.slider("Alcohol (%)", 8.0, 15.0, 10.5)

# ------------------------------
# Create input dataframe
# ------------------------------
input_data = pd.DataFrame([[ 
    fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
    chlorides, free_sulfur, total_sulfur, density,
    ph, sulphates, alcohol
]], columns=[
    'fixed acidity', 'volatile acidity', 'citric acid',
    'residual sugar', 'chlorides', 'free sulfur dioxide',
    'total sulfur dioxide', 'density', 'pH',
    'sulphates', 'alcohol'
])

# ------------------------------
# Prediction
# ------------------------------
if st.button("Predict Wine Quality 🍷"):
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)
    predicted_quality = int(round(prediction[0]))

    # Choose color based on quality
    if predicted_quality >= 7:
        color = "#2e7d32"  # Green
        quality_text = "Good Quality"
    elif predicted_quality >= 5:
        color = "#ff9800"  # Orange
        quality_text = "Average Quality"
    else:
        color = "#d32f2f"  # Red
        quality_text = "Low Quality"

    # Display prediction in colored card
    st.markdown(
        f"""
        <div style='
            background-color: rgba(255, 255, 255, 0.8);
            padding: 20px; 
            border-radius: 15px; 
            color: {color};
            font-size: 24px;
            font-weight: bold;
            text-align: center;
        '>
        🍇 Predicted Wine Quality: {predicted_quality} / 10<br>
        ✨ {quality_text}
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()
st.caption("Made with ❤️ using Streamlit & Machine Learning")
