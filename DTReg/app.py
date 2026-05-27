import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Decision Tree Regression",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.stApp{
    background-color:#eef4ff;
}

h1{
    color:#1d3557;
    text-align:center;
}

.stButton>button{
    background-color:#457b9d;
    color:white;
    border-radius:10px;
    height:3em;
    width:100%;
    font-size:18px;
}

.result{
    background-color:#d8f3dc;
    padding:15px;
    border-radius:10px;
    text-align:center;
    font-size:24px;
    color:#1b4332;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("Car Price Prediction")
st.write("Decision Tree Regression Project")

# ---------------- LOAD DATA ----------------
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(BASE_DIR, "data", "CarPrice_Assignment.csv")

df = pd.read_csv(file_path)

# ---------------- DATASET PREVIEW ----------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# ---------------- FEATURES ----------------
features = [
    'wheelbase',
    'carlength',
    'carwidth',
    'carheight',
    'curbweight',
    'enginesize',
    'horsepower',
    'citympg',
    'highwaympg'
]

X = df[features]
y = df['price']

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------
model = DecisionTreeRegressor(
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------
y_pred = model.predict(X_test)

# ---------------- SCORE ----------------
score = r2_score(y_test, y_pred)

st.subheader("Model Performance")
st.success(f"R² Score : {score:.2f}")

# ---------------- USER INPUT ----------------
st.subheader("Enter Car Details")

wheelbase = st.slider("Wheel Base", 80.0, 130.0, 95.0)
carlength = st.slider("Car Length", 140.0, 220.0, 170.0)
carwidth = st.slider("Car Width", 60.0, 80.0, 65.0)
carheight = st.slider("Car Height", 45.0, 65.0, 55.0)
curbweight = st.slider("Curb Weight", 1500, 4500, 2500)
enginesize = st.slider("Engine Size", 50, 350, 120)
horsepower = st.slider("Horse Power", 40, 300, 100)
citympg = st.slider("City MPG", 10, 60, 25)
highwaympg = st.slider("Highway MPG", 10, 60, 30)

# ---------------- PREDICTION ----------------
if st.button("Predict Price"):

    input_data = pd.DataFrame({
        'wheelbase':[wheelbase],
        'carlength':[carlength],
        'carwidth':[carwidth],
        'carheight':[carheight],
        'curbweight':[curbweight],
        'enginesize':[enginesize],
        'horsepower':[horsepower],
        'citympg':[citympg],
        'highwaympg':[highwaympg]
    })

    prediction = model.predict(input_data)

    st.markdown(
        f'<div class="result">Predicted Car Price: ${prediction[0]:,.2f}</div>',
        unsafe_allow_html=True
    )

# =====================================================
# GRAPH 1 : FEATURE IMPORTANCE
# =====================================================

st.subheader("Feature Importance")

importance = model.feature_importances_

fig1, ax1 = plt.subplots(figsize=(8,5))

ax1.barh(features, importance)

ax1.set_xlabel("Importance")
ax1.set_ylabel("Features")
ax1.set_title("Feature Importance")

st.pyplot(fig1)

# =====================================================
# GRAPH 2 : ACTUAL VS PREDICTED
# =====================================================

st.subheader("Actual vs Predicted Prices")

fig2, ax2 = plt.subplots(figsize=(6,6))

ax2.scatter(y_test, y_pred)

ax2.set_xlabel("Actual Prices")
ax2.set_ylabel("Predicted Prices")
ax2.set_title("Actual vs Predicted")

st.pyplot(fig2)

# =====================================================
# GRAPH 3 : PRICE DISTRIBUTION
# =====================================================

st.subheader("Car Price Distribution")

fig3, ax3 = plt.subplots(figsize=(8,5))

ax3.hist(df['price'], bins=20)

ax3.set_xlabel("Price")
ax3.set_ylabel("Frequency")
ax3.set_title("Distribution of Car Prices")

st.pyplot(fig3)
