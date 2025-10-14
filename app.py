
# Amend the Streamlit app to hide 4 fields and set them to sensible defaults
# Hidden fields: neighbourhood, number_of_reviews, reviews_per_month, calculated_host_listings_count

import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Airbnb price predictor", page_icon="🏙️", layout="centered")
st.title("Airbnb price predictor")
st.caption("Welcome")

@st.cache_resource
def load_artifacts():
    scaler = joblib.load("scaler.pkl")
    try:
        model = joblib.load("model.pkl")
    except Exception as e:
        model = None
        st.error("Failed to load model.pkl. This is often a numpy/joblib version issue. Try aligning numpy and joblib versions used in training and deployment.")
        st.exception(e)
    return scaler, model

scaler, model = load_artifacts()

# Determine expected feature names from scaler
if hasattr(scaler, "feature_names_in_"):
    expected_cols = list(scaler.feature_names_in_)
else:
    st.stop()

# Load dataset (if available) to get neighbourhoods and frequency encoding
neigh_freq_map = {}
try:
    df_ref = pd.read_csv("AB_NYC_2019.csv")
    if "neighbourhood" in df_ref.columns:
        neigh_freq_map = df_ref["neighbourhood"].value_counts().to_dict()
except Exception:
    pass

st.header("Enter listing details")

# Categorical inputs
ng_options = ["Brooklyn", "Manhattan", "Queens", "Staten Island", "Bronx"]
rt_options = ["Entire home/apt", "Private room", "Shared room"]

neighbourhood_group = st.selectbox("Borough", options=ng_options, index=1)
room_type = st.selectbox("Room Type", options=rt_options, index=0)

# Numeric inputs
col1, col2 = st.columns(2)
with col1:
    latitude = st.slider("Latitude", min_value=40.5, max_value=41.0, value=40.73, step=0.001, format="%.2f")
    minimum_nights = st.slider("Minimum nights", min_value=1, max_value=365, value=2, step=1)
with col2:
    longitude = st.slider("Longitude", min_value=-74.3, max_value=-73.7, value=-73.95, step=0.001, format="%.2f")
    availability_365 = st.slider("Availability (365 days)", min_value=0, max_value=365, value=180, step=1)

# Hidden fields - set to sensible defaults
neighbourhood = "Harlem"
number_of_reviews = 5
reviews_per_month = 0.5
calculated_host_listings_count = 1

# Build model-ready row matching scaler.feature_names_in_
row_dict = {}

# 1) neighbourhood numeric encoding (frequency encoding fallback)
if neighbourhood in neigh_freq_map:
    row_dict["neighbourhood"] = float(neigh_freq_map.get(neighbourhood, 0))
else:
    row_dict["neighbourhood"] = 0.0

# 2) direct numeric features
row_dict["latitude"] = float(latitude)
row_dict["longitude"] = float(longitude)
row_dict["minimum_nights"] = int(minimum_nights)
row_dict["number_of_reviews"] = int(number_of_reviews)
row_dict["reviews_per_month"] = float(reviews_per_month)
row_dict["calculated_host_listings_count"] = int(calculated_host_listings_count)
row_dict["availability_365"] = int(availability_365)

# 3) one-hot features for neighbourhood_group (Bronx is baseline)
for ng in ["Brooklyn", "Manhattan", "Queens", "Staten Island"]:
    key = "neighbourhood_group_" + ng
    row_dict[key] = 1 if neighbourhood_group == ng else 0

# 4) one-hot features for room_type (Entire home/apt baseline)
for rt in ["Private room", "Shared room"]:
    key = "room_type_" + rt
    row_dict[key] = 1 if room_type == rt else 0

# Ensure all expected columns exist in row_dict, fill missing with 0
for c in expected_cols:
    if c not in row_dict:
        row_dict[c] = 0

# Order columns to exactly match scaler expectations
X_df = pd.DataFrame([[row_dict[c] for c in expected_cols]], columns=expected_cols)



if st.button("Predict price"):
    try:
        X_scaled = scaler.transform(X_df.values)
        if model is None:
            st.warning("Model not loaded, cannot predict. See error above.")
        else:
            y_pred = model.predict(X_scaled)[0]
            st.success("Predicted nightly price: $" + str(round(float(y_pred), 2)))
    except Exception as e:
        st.error("Prediction failed. Verify that your training preprocessing matches this app.")
        st.exception(e)





