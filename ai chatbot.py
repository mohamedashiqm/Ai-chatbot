import json
import random
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INTENTS_FILE = BASE_DIR / "data" / "intents.json"

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)


# --------------------------------------------------
# Load chatbot data
# --------------------------------------------------

@st.cache_data
def load_intents():
    with open(INTENTS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["intents"]


# --------------------------------------------------
# Build NLP model
# --------------------------------------------------

@st.cache_resource
def build_model(intents):
    patterns = []
    tags = []
    responses = {}

    for intent in intents:
        tag = intent["tag"]
        responses[tag] = intent["responses"]

        for pattern in intent["patterns"]:
            patterns.append(pattern)
            tags.append(tag)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )

    pattern_matrix = vectorizer.fit_transform(patterns)

    return vectorizer, pattern_matrix, tags, responses


# --------------------------------------------------
# Generate response
# --------------------------------------------------

def get_response(message, vectorizer, pattern_matrix, tags, responses):

    user_vector = vectorizer.transform([message])

    similarity_scores = cosine_similarity(
        user_vector,
        pattern_matrix
    )[0]

    best_index = similarity_scores.argmax()
    confidence = float(similarity_scores[best_index])

    # Minimum confidence threshold
    if confidence < 0.20:
        return (
            "Sorry, I don't understand that yet. "
            "Please try asking something else.",
            confidence
        )

    predicted_tag = tags[best_index]

    answer = random.choice(
        responses[predicted_tag]
    )

    return answer, confidence


# --------------------------------------------------
# Load model
# --------------------------------------------------

intents = load_intents()

vectorizer, pattern_matrix, tags, responses = build_model(
    intents
)


# --------------------------------------------------
# UI
# --------------------------------------------------

st.title("🤖 AI Chatbot")

st.write(
    "A simple NLP-based chatbot built using "
    "Python, TF-IDF and cosine similarity."
)


# --------------------------------------------------
# Chat history
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 How can I help you?"
        }
    ]


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# --------------------------------------------------
# User input
# --------------------------------------------------

user_message = st.chat_input(
    "Type your message..."
)


if user_message:

    # Add user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    # Generate response
    answer, confidence = get_response(
        user_message,
        vectorizer,
        pattern_matrix,
        tags,
        responses
    )

    # Add chatbot response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    st.rerun()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("About")

    st.write(
        """
        **AI Chatbot**

        Technologies used:

        - Python
        - NLP
        - TF-IDF
        - Cosine Similarity
        - Streamlit
        """
    )

    st.divider()

    st.write(
        "The chatbot matches your message "
        "with predefined intents."
    )
