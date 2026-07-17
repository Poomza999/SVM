import streamlit as st
import pickle

st.write("Starting app...")

try:
    with open("loan_svm_model.pkl", "rb") as file:
        model = pickle.load(file)
    st.success("Model loaded successfully!")

except Exception as e:
    st.exception(e)