

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Survival Prediction", page_icon=":chart_with_upwards_trend:",layout="wide")
st.title("Titanic Survival Prediction")

model = joblib.load("models/logistic_regression_model.pkl")

pclass = st.selectbox("Passenger Class", [1,2,3])
sex = st.selectbox("Sex", ["male","female"])
age = st.number_input("Age", min_value=0, max_value=100, value=30)
fare = st.number_input("Fare", min_value=0.0, value=50.0)

if st.button("Predict Survival"):
    sex_val = 0 if sex=="male" else 1
    input_data = pd.DataFrame([[pclass, sex_val, age, fare]], 
                              columns=['Pclass','Sex','Age','Fare'])
    prediction = model.predict(input_data)[0]
    st.success("Survived" if prediction==1 else "Did not survive")
