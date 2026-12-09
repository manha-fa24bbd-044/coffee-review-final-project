
import re
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Coffee Review Quality Classifier", page_icon="☕")
st.title("☕ Coffee Review Quality Classifier")
st.write("Enter a coffee tasting description to predict its review quality tier.")

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_coffee_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    return model, vectorizer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

model, vectorizer = load_artifacts()
user_text = st.text_area(
    "Enter tasting notes:",
    placeholder="Example: Sweetly floral, with jasmine, apricot and honey; syrupy mouthfeel, long finish."
)

if st.button("Predict quality tier"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        features = vectorizer.transform([clean_text(user_text)])
        prediction = model.predict(features)[0]

        st.subheader("Predicted quality tier")
        if prediction == "Outstanding":
            st.success(f"Tier: {prediction}")
        elif prediction == "Very Good":
            st.info(f"Tier: {prediction}")
        else:
            st.warning(f"Tier: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            scores = pd.DataFrame({
                "Class": model.classes_,
                "Probability": probabilities
            }).sort_values("Probability", ascending=False)
            st.subheader("Class probability scores")
            st.dataframe(scores, use_container_width=True)
            st.bar_chart(scores.set_index("Class"))

st.caption("Academic text classification project. Predicts a reviewer-style quality tier from tasting notes only.")
