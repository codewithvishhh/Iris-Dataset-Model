import streamlit as st
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder

st.title("Iris Dataset Prediction")

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

sepal_length = st.slider("Sepal Length(cm)", 1.0, 8.0)
sepal_width = st.slider("Sepal Width(cm)", 1.0, 4.5)
petal_length = st.slider("Petal Length(cm)", 1.0, 7.0)
petal_width = st.slider("Petal Width(cm)", 1.0  , 2.5)

if st.button("Predict"):
    # IMPORTANT: Features must be in the SAME ORDER as training
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    
    le = LabelEncoder()
    le.fit(['setosa', 'versicolor', 'virginica'])
    flower_name = le.inverse_transform([prediction])[0]
    
    st.success(f"Predicted Iris Class: {flower_name}")