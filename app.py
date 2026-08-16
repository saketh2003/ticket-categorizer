import streamlit as st
import pickle
import re


# ==========================================
# Load trained model and TF-IDF vectorizer
# ==========================================

with open("ticket_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)


# ==========================================
# Text Cleaning
# ==========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ==========================================
# Priority Detection
# ==========================================

urgent_keywords = [
    "urgent",
    "down",
    "not working",
    "failed",
    "error",
    "blocked",
    "cannot access",
    "unable to login",
    "crashed",
    "crash"
]


def get_priority(ticket):

    ticket_lower = ticket.lower()

    for keyword in urgent_keywords:

        if keyword in ticket_lower:
            return "URGENT"

    return "NORMAL"


# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(
    page_title="AI Ticket Categorizer",
    page_icon="🎫"
)

st.title("🎫 AI Support Ticket Categorizer")

st.write(
    "Enter a support ticket and the system "
    "will automatically classify it."
)


# ==========================================
# Ticket Input
# ==========================================

ticket = st.text_area(
    "Enter your support ticket:",
    placeholder="Example: My refund has not arrived yet..."
)


# ==========================================
# Classify Button
# ==========================================

if st.button("Classify Ticket"):

    if ticket.strip() == "":

        st.warning(
            "Please enter a support ticket."
        )

    else:

        # Clean ticket
        cleaned_ticket = clean_text(ticket)


        # Convert text into TF-IDF
        ticket_tfidf = tfidf.transform(
            [cleaned_ticket]
        )


        # Predict category
        prediction = model.predict(
            ticket_tfidf
        )[0]


        # Get probabilities
        probabilities = model.predict_proba(
            ticket_tfidf
        )[0]


        # Highest probability
        confidence = probabilities.max()


        # Priority
        priority = get_priority(ticket)


        # ==================================
        # Display Results
        # ==================================

        st.subheader("Prediction")

        st.write(
            f"**Category:** {prediction}"
        )

        st.write(
            f"**Confidence:** "
            f"{confidence * 100:.2f}%"
        )

        st.write(
            f"**Priority:** {priority}"
        )


        # ==================================
        # Human Review
        # ==================================

        threshold = 0.60

        if confidence < threshold:

            st.warning(
                "⚠️ Needs Human Review"
            )

        else:

            st.success(
                "✅ Automatically Routed"
            )