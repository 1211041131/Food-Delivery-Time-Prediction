import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .st-key-prediction_result {
        border-left: 4px solid #B91C38;
        border-radius: 12px;
        padding-left: 16px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND ENCODER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():

    model = joblib.load(
        BASE_DIR / "best_xgboost_model.pkl"
    )

    encoder = joblib.load(
        BASE_DIR / "encoder.pkl"
    )

    feature_columns = joblib.load(
        BASE_DIR / "feature_columns.pkl"
    )

    return model, encoder, feature_columns


try:
    model, encoder, feature_columns = load_artifacts()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.caption("MACHINE LEARNING / FOOD DELIVERY ANALYTICS")

st.title("🛵 Food Delivery Time Predictor")

st.markdown(
    "Estimate your food delivery time using machine learning "
    "and real-world delivery conditions."
)

st.divider()

st.subheader("Delivery Information")

st.caption(
    "Enter the delivery partner, order and route details below."
)


# ==========================================
# INPUT LAYOUT
# ==========================================

col1, col2, col3 = st.columns(3, gap="medium")


# ==========================================
# CARD 1: DELIVERY PARTNER
# ==========================================

with col1:

    with st.container(border=True):

        st.subheader("👤 Delivery Partner")

        st.caption("Rider and vehicle information")

        age = st.slider(
            "Delivery Partner Age",
            18, 50, 25,
            help="Age of the delivery partner in years."
        )

        rating = st.slider(
            "Delivery Partner Rating",
            1.0, 5.0, 4.5,
            help="Average customer rating of the delivery partner."
        )

        vehicle_type = st.selectbox(
            "Vehicle Type",
            [
                "motorcycle",
                "scooter",
                "electric_scooter",
                "bicycle"
            ],
            format_func=lambda x: x.replace("_", " ").title(),
            help="Type of vehicle used for delivery."
        )

        vehicle_condition = st.selectbox(
            "Vehicle Condition",
            [0, 1, 2, 3],
            help="Vehicle condition code from the original dataset."
        )

        multiple_deliveries = st.selectbox(
            "Multiple Deliveries",
            [0, 1, 2, 3],
            help="Multiple-delivery count recorded for this order."
        )


# ==========================================
# CARD 2: ORDER DETAILS
# ==========================================

with col2:

    with st.container(border=True):

        st.subheader("📦 Order Details")

        st.caption("Order type and timing information")

        order_type = st.selectbox(
            "Order Type",
            ["Meal", "Snack", "Drinks", "Buffet"],
            help="Category of food ordered by the customer."
        )

        order_hour = st.slider(
            "Order Hour (24-hour format)",
            0, 23, 12,
            help="Hour at which the customer placed the order."
        )

        weekend = st.selectbox(
            "Weekend",
            ["No", "Yes"],
            help="Whether the order was placed on Saturday or Sunday."
        )

        festival = st.selectbox(
            "Festival",
            ["No", "Yes"],
            help="Whether the delivery occurs during a festival."
        )


# ==========================================
# CARD 3: ROUTE AND ENVIRONMENT
# ==========================================

with col3:

    with st.container(border=True):

        st.subheader("📍 Route & Environment")

        st.caption("Distance, location and external conditions")

        distance = st.number_input(
            "Distance (km)",
            min_value=0.1,
            max_value=99.9,
            value=5.0,
            help="Straight-line distance between restaurant and customer."
        )

        city = st.selectbox(
            "City Type",
            ["Metropolitian", "Urban", "Semi-Urban"],
            format_func=lambda x: (
                "Metropolitan" if x == "Metropolitian" else x
            ),
            help="Classification of the delivery location."
        )

        traffic = st.selectbox(
            "Traffic Density",
            ["Low", "Medium", "High", "Jam"],
            help="Traffic conditions along the delivery route."
        )

        weather = st.selectbox(
            "Weather Conditions",
            [
                "Sunny",
                "Cloudy",
                "Fog",
                "Stormy",
                "Sandstorms",
                "Windy"
            ],
            help="Weather conditions during delivery."
        )


# ==========================================
# PREDICTION BUTTON
# ==========================================

st.divider()

predict_button = st.button(
    "⚡ Predict Delivery Time",
    type="primary",
    width="stretch"
)


# ==========================================
# MODEL PREDICTION
# ==========================================

prediction = None
prediction_error = None

if predict_button:

    try:

        # Traffic ordinal encoding
        traffic_mapping = {
            "Low": 0,
            "Medium": 1,
            "High": 2,
            "Jam": 3
        }

        # Create input dataframe
        input_data = pd.DataFrame([{
            "Delivery_person_Age": age,
            "Delivery_person_Ratings": rating,
            "Vehicle_condition": vehicle_condition,
            "multiple_deliveries": multiple_deliveries,
            "Road_traffic_density": traffic_mapping[traffic],
            "Festival": int(festival == "Yes"),
            "Distance_km": distance,
            "Order_hour": order_hour,
            "Is_weekend": int(weekend == "Yes"),
            "Weather_conditions": weather,
            "Type_of_order": order_type,
            "Type_of_vehicle": vehicle_type,
            "City": city
        }])

        # Categorical columns
        cat_cols = [
            "Weather_conditions",
            "Type_of_order",
            "Type_of_vehicle",
            "City"
        ]

        # One-hot encoding
        encoded_data = encoder.transform(
            input_data[cat_cols]
        )

        encoded_df = pd.DataFrame(
            encoded_data,
            columns=encoder.get_feature_names_out(cat_cols),
            index=input_data.index
        )

        # Combine numerical and categorical features
        final_input = pd.concat(
            [
                input_data.drop(columns=cat_cols),
                encoded_df
            ],
            axis=1
        )

        # Maintain original training feature order
        final_input = final_input[feature_columns]

        # Generate prediction
        prediction = float(
            model.predict(final_input)[0]
        )

    except Exception as e:

        prediction_error = str(e)


# ==========================================
# PREDICTION RESULT CARD
# ==========================================

with st.container(
    border=True,
    key="prediction_result"
):

    st.subheader("⏱️ Estimated Delivery Time")

    if prediction_error is not None:

        st.error(f"Prediction failed: {prediction_error}")

    elif prediction is not None:

        st.metric(
            label="Predicted delivery duration",
            value=f"{prediction:.1f} min"
        )

        st.success("Prediction completed successfully!")

        st.caption(
            "Estimated using the trained XGBoost regression model."
        )

    else:

        st.metric(
            label="Predicted delivery duration",
            value="— min"
        )

        st.caption(
            "Enter your delivery details and click Predict."
        )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.divider()

st.subheader("📊 Model Performance")

metric1, metric2, metric3 = st.columns(3)

with metric1:

    st.metric(
        "ML Algorithm",
        "XGBoost",
        border=True
    )

with metric2:

    st.metric(
        "Test R² Score",
        "0.8178",
        border=True
    )

with metric3:

    st.metric(
        "Test RMSE",
        "4.01 min",
        border=True
    )

st.caption(
    "Performance metrics recorded during model development."
)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Food Delivery Time Prediction | Machine Learning Project"
)

st.caption(
    "Powered by XGBoost and Streamlit"
)