import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="Spam Classifier", page_icon="🚨")
st.title("🚨 Email / SMS Spam Classifier")
st.write("Type a message and I will tell you if it is SPAM or NOT SPAM")

# Load & Train Model (only once)
@st.cache_resource
def train_model():
    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X, df["label"])
    return model, vectorizer

model, vectorizer = train_model()

# Input Box
msg = st.text_area("Enter your message here:", placeholder="Example: Congratulations! You won $1000...")

if st.button("Check Spam"):
    if msg.strip() == "":
        st.warning("Please type a message first!")
    else:
        result = model.predict(vectorizer.transform([msg]))[0]
        if result == 1:
            st.error("🚨 This is SPAM!")
        else:
            st.success("✅ This is NOT SPAM - Safe message")