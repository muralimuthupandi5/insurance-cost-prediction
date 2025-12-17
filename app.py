import pandas as pd
import numpy as np
import joblib
import streamlit as st
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer

st.set_page_config(page_title="Abc Insurance Quatation:", page_icon="📑❤️", layout="centered")
st.title("Insurance Quatation APP")
st.write("Explore and Predict Insurance Premium")


url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

x = df.drop("charges", axis=1)
y = df["charges"]

num_cols = ["age", "bmi", "children"]
cat_cols = ["sex", "smoker", "region"]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(drop="first"), cat_cols),
    ("num", "passthrough", num_cols)
])

x_transformed = preprocess.fit_transform(x)
model = LinearRegression()
model.fit(x_transformed, y)

age = st.number_input("Age", min_value=1, max_value=100)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI")
children = st.number_input("Children", min_value=0, max_value=10)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])

input_data = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker],
    "region": [region]
})

if st.button("Quote"):
    transformed = preprocess.transform(input_data)
    prediction = model.predict(transformed)[0]
    st.success(f"Estimated Insurance Cost: ${prediction:,.2f}")
