
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬"
)

# Title
st.title("🎬 Movie Review Sentiment Analysis")

st.write("Enter your movie review below to predict its sentiment.")

# User input
review = st.text_area("Enter Movie Review:")

# Predict button
if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review.")

    else:
        review_vector = vectorizer.transform([review])
        prediction = model.predict(review_vector)[0]

        if prediction == "Positive":
            st.success("😊 Positive Review!")

        else:
            st.error("😞 Negative Review!")

st.caption("Powered by Python, Count Vectorizer and Machine Learning")
