import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load Trained Model
# -----------------------------
MODEL_PATH = "california_dt_model.pkl"  # Make sure model is in the same folder
model = joblib.load(MODEL_PATH)

# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="QuickHouse – California House Predictor",
    layout="centered",
    page_icon="🏠"
)

# Modern colors & styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to right, #fefcea, #f1da36);
    }
    .stButton>button {
        background-color: #f36f6f;
        color: white;
        font-size:16px;
        border-radius:10px;
    }
    .stSlider>div>div>div>div {
        color:#333333;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Title & Description
st.title("🏠 QuickHouse – California House Price Predictor")
st.markdown("""
Predict the **median house value** in California using a trained Decision Tree Regressor.
Adjust the sliders to input house features and see the predicted value visually!
""")

# -----------------------------
# User Input Sliders
# -----------------------------
MedInc = st.slider("Median Income (10k USD)", 1.0, 15.0, 5.0)
HouseAge = st.slider("House Age (years)", 1, 50, 20)
AveRooms = st.slider("Average Rooms per Household", 1.0, 10.0, 5.0)
AveBedrms = st.slider("Average Bedrooms per Household", 0.5, 5.0, 1.0)
Population = st.slider("Population", 100, 5000, 1000)
AveOccup = st.slider("Average Occupants per Household", 1.0, 10.0, 3.0)
Latitude = st.slider("Latitude", 32.0, 42.0, 36.0)
Longitude = st.slider("Longitude", -124.0, -114.0, -119.0)

# Convert user input to numpy array
input_features = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                            Population, AveOccup, Latitude, Longitude]])

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict House Price"):
    prediction = model.predict(input_features)[0]
    st.success(f"🏠 Predicted Median House Value: **${prediction*100000:,.2f}**")

    # -----------------------------
    # Visualization - Elegant Graph
    # -----------------------------
    # Create a simple dataframe for plotting
    df_plot = pd.DataFrame({
        'Actual vs Predicted': ['Predicted Price'],
        'Value ($)': [prediction*100000]
    })

    # Matplotlib figure
    fig, ax = plt.subplots(figsize=(6,4))
    bars = ax.bar(df_plot['Actual vs Predicted'], df_plot['Value ($)'], color="#f36f6f")
    ax.set_ylabel("House Value ($)", fontsize=12)
    ax.set_title("Predicted House Price Visualization", fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Show value on top of bar
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 10000, f"${yval:,.0f}", ha='center', va='bottom', fontsize=12)

    st.pyplot(fig)
