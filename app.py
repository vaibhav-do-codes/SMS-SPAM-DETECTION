import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="wide"
)

# ===============================
# TITLE
# ===============================
st.title("📩 SMS Spam Detection System")
st.markdown(
    """
    An end-to-end **NLP-based spam detection app** using  
    **TF-IDF + Naive Bayes**, built with **Streamlit**.
    """
)

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_spam_sms.csv")
    df = df.dropna(subset=["clean_message", "label"])
    df["label"] = df["label"].astype(int)
    return df

df = load_data()

# ===============================
# TRAIN MODEL
# ===============================
@st.cache_resource
def train_model(df):
    X = df["clean_message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=3000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "feature_names": vectorizer.get_feature_names_out(),
        "spam_log_prob": model.feature_log_prob_[1]
    }

    return model, vectorizer, metrics

model, vectorizer, metrics = train_model(df)

# ===============================
# METRICS DASHBOARD
# ===============================
st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{metrics['accuracy']:.2f}")
col2.metric("Precision", f"{metrics['precision']:.2f}")
col3.metric("Recall", f"{metrics['recall']:.2f}")
col4.metric("F1 Score", f"{metrics['f1']:.2f}")

# ===============================
# CONFUSION MATRIX
# ===============================
st.subheader("🔍 Confusion Matrix")

fig_cm, ax_cm = plt.subplots()
disp = ConfusionMatrixDisplay(confusion_matrix=metrics["confusion_matrix"])
disp.plot(ax=ax_cm)
st.pyplot(fig_cm)

# ===============================
# USER INPUT
# ===============================
st.subheader("✉️ Try It Yourself")

user_sms = st.text_area(
    "Enter an SMS message:",
    height=120,
    placeholder="Congratulations! You have won a free prize..."
)

if st.button("🔍 Predict"):
    if user_sms.strip():
        vec = vectorizer.transform([user_sms])
        prediction = model.predict(vec)[0]
        confidence = np.max(model.predict_proba(vec))

        if prediction == 1:
            st.error(f"🚫 SPAM detected (Confidence: {confidence:.2f})")
        else:
            st.success(f"✅ NOT SPAM (Confidence: {confidence:.2f})")
    else:
        st.warning("Please enter a message.")

# ===============================
# TOP SPAM WORDS
# ===============================
st.subheader("🔥 Top Spam-Indicative Words")

top_idx = np.argsort(metrics["spam_log_prob"])[-15:]
top_words = [metrics["feature_names"][i] for i in top_idx]
top_scores = metrics["spam_log_prob"][top_idx]

fig_words, ax_words = plt.subplots()
ax_words.barh(top_words, top_scores)
ax_words.set_title("Words Most Associated With Spam")
ax_words.set_xlabel("Log Probability")
st.pyplot(fig_words)

# ===============================
# DATASET INSIGHTS
# ===============================
st.subheader("📈 Dataset Overview")

colA, colB = st.columns(2)

with colA:
    st.write("Class Distribution")
    st.bar_chart(df["label"].value_counts())

with colB:
    st.write("Sample Messages")
    st.dataframe(df.sample(5))
