
import re
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model" / "best_news_classifier.keras"
TOKENIZER_PATH = PROJECT_ROOT / "artifacts" / "tokenizer" / "tokenizer.pkl"
LABEL_ENCODER_PATH = PROJECT_ROOT / "artifacts" / "label_encoder" / "label_encoder.pkl"

# Fallback mapping if you do not use a saved LabelEncoder.
CLASS_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}


# ============================================================
# 2. LOAD TRAINED ARTIFACTS
# ============================================================

@st.cache_resource
def load_artifacts():

    # Check that required files exist
    required_files = [MODEL_PATH, TOKENIZER_PATH]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {file_path}"
            )

    # Load trained Keras model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load fitted Keras Tokenizer
    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    # Load label encoder if available
    if LABEL_ENCODER_PATH.exists():
        with open(LABEL_ENCODER_PATH, "rb") as file:
            label_encoder = pickle.load(file)
    else:
        label_encoder = None

    # Get sequence length from the model input shape
    max_sequence_length = model.input_shape[1]

    if max_sequence_length is None:
        raise ValueError(
            "The model must have a fixed input sequence length."
        )

    return model, tokenizer, label_encoder, max_sequence_length


# ============================================================
# 3. TEXT PREPROCESSING
# ============================================================

def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Keep letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 4. TOKENIZATION AND PADDING
# ============================================================

def prepare_input(text, tokenizer, max_sequence_length):

    # Apply preprocessing
    cleaned_text = preprocess_text(text)

    if not cleaned_text:
        raise ValueError(
            "The article contains no valid text after preprocessing."
        )

    # Convert words into integer sequences
    sequence = tokenizer.texts_to_sequences([cleaned_text])

    # Pad or truncate to the model's expected input length
    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    return padded_sequence, cleaned_text


# ============================================================
# 5. PREDICTION
# ============================================================

def predict_article(text, model, tokenizer, label_encoder, max_sequence_length):

    padded_sequence, cleaned_text = prepare_input(
        text,
        tokenizer,
        max_sequence_length
    )

    # Get prediction probabilities
    probabilities = model.predict(
        padded_sequence,
        verbose=0
    )[0]

    # Get predicted class index
    predicted_index = int(np.argmax(probabilities))

    # Convert predicted index into category name
    if label_encoder is not None:
        predicted_category = str(
            label_encoder.inverse_transform([predicted_index])[0]
        )
    else:
        predicted_category = CLASS_NAMES.get(
            predicted_index,
            f"Class {predicted_index}"
        )

    # Build probabilities DataFrame
    if label_encoder is not None:
        categories = [
            str(label)
            for label in label_encoder.classes_
        ]
    else:
        categories = [
            CLASS_NAMES.get(i, f"Class {i}")
            for i in range(len(probabilities))
        ]

    results = pd.DataFrame({
        "Category": categories,
        "Probability": probabilities
    })

    results["Probability (%)"] = (
        results["Probability"] * 100
    ).round(2)

    results = results.sort_values(
        by="Probability",
        ascending=False
    )

    return predicted_category, results, cleaned_text


# ============================================================
# 6. STREAMLIT INTERFACE
# ============================================================

st.set_page_config(
    page_title="News Classification",
    page_icon="📰",
    layout="centered"
)

st.title("📰 News Classification")
st.write(
    "Enter or upload a news article to predict its category "
    "using the trained deep learning model."
)

# Load artifacts
try:
    model, tokenizer, label_encoder, max_sequence_length = load_artifacts()

except Exception as error:
    st.error(f"Error loading model artifacts: {error}")
    st.stop()


st.success("Model and tokenizer loaded successfully.")

st.caption(
    f"Model input length: {max_sequence_length} tokens"
)

st.divider()


# ============================================================
# 7. ARTICLE INPUT
# ============================================================

st.subheader("Enter your news article")

article_text = st.text_area(
    "Article text",
    height=250,
    placeholder="Paste your news article here..."
)

st.write("Or upload a text file:")

uploaded_file = st.file_uploader(
    "Upload a .txt file",
    type=["txt"]
)

# Use uploaded article when available
if uploaded_file is not None:
    try:
        uploaded_text = uploaded_file.getvalue().decode("utf-8")
        article_text = uploaded_text
        st.info("Article loaded from uploaded file.")

    except UnicodeDecodeError:
        st.error("Unable to read this file. Please use UTF-8 encoding.")
        article_text = ""


# ============================================================
# 8. PREDICTION BUTTON
# ============================================================

if st.button("Classify Article", type="primary", use_container_width=True):

    if not article_text or not article_text.strip():

        st.warning("Please enter or upload a news article.")

    else:

        try:
            predicted_category, results, cleaned_text = predict_article(
                article_text,
                model,
                tokenizer,
                label_encoder,
                max_sequence_length
            )

            st.divider()
            st.subheader("Prediction Results")

            # Predicted category
            st.metric(
                label="Predicted Category",
                value=predicted_category
            )

            # Probability visualization
            st.subheader("Category Probabilities")

            chart_data = results.set_index("Category")[
                "Probability (%)"
            ]

            st.bar_chart(chart_data)

            # Detailed probability table
            st.subheader("Detailed Probabilities")

            st.dataframe(
                results[["Category", "Probability (%)"]],
                use_container_width=True,
                hide_index=True
            )

            # Highest probability
            confidence = results.iloc[0]["Probability (%)"]

            st.info(
                f"The model assigned {confidence}% probability "
                f"to the predicted category."
            )

            # Optional preprocessing inspection
            with st.expander("View preprocessed article"):
                st.write(cleaned_text)

        except Exception as error:
            st.error(f"Prediction failed: {error}")
