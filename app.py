"""Streamlit Web Application for CodeAlpha FAQ Chatbot.

Provides a clean, responsive, and interactive chat interface:
- Multi-turn conversation display with user and bot chat bubbles.
- Dynamic confidence indicator pill for retrieval quality.
- Sidebar controls (Similarity threshold slider, category browser, sample questions).
- Diagnostic drawer displaying matched question, category, and score.
- Full reset / conversation clear button.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path so src imports work reliably
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st
from src.chatbot import FAQChatbot, ChatbotResponse

# Page configuration
st.set_page_config(
    page_title="UniAssist FAQ Chatbot | CodeAlpha AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for modern cards and chat bubbles
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 10px 16px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 12px;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 12px;
    }
    .badge-success {
        background-color: #DEF7EC;
        color: #03543F;
    }
    .badge-warning {
        background-color: #FEF08A;
        color: #713F12;
    }
    .stChatMessage {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing University FAQs with TF-IDF...")
def get_chatbot_instance() -> FAQChatbot:
    """Initialize and cache the FAQ chatbot instance."""
    dataset_path = PROJECT_DIR / "data" / "faqs.json"
    bot = FAQChatbot(
        dataset_path=dataset_path,
        similarity_threshold=0.35,
    )
    return bot


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello! Welcome to the University Academic & Student Services FAQ Portal.**\n\n"
                    "I am an intelligent FAQ Assistant powered by Natural Language Processing (NLP), "
                    "TF-IDF vector representations, and Cosine Similarity retrieval.\n\n"
                    "Feel free to ask questions about **admissions, course registration, tuition fees, "
                    "exam schedules, transcripts, Wi-Fi**, and student life! You can also select "
                    "any sample question from the left sidebar."
                ),
                "metadata": None,
            }
        ]
    if "user_query_input" not in st.session_state:
        st.session_state.user_query_input = ""


def handle_send_message(user_query: str, chatbot: FAQChatbot, threshold: float) -> None:
    """Process user message and update chat history."""
    if not user_query or not user_query.strip():
        return

    chatbot.set_threshold(threshold)

    # Append user question
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Retrieve response
    response: ChatbotResponse = chatbot.get_response(user_query)

    # Format assistant response
    metadata = {
        "score": response.confidence_score,
        "is_fallback": response.is_fallback,
        "matched_question": response.matched_question,
        "category": response.category,
        "faq_id": response.faq_id,
    }

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "metadata": metadata,
        }
    )


def main() -> None:
    """Main Streamlit execution loop."""
    initialize_session_state()
    chatbot = get_chatbot_instance()

    # Sidebar
    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/graduation-cap.png",
            width=64,
        )
        st.title("🎓 UniAssist Controls")
        st.markdown("**CodeAlpha AI Internship Project**")
        st.markdown("---")

        # Similarity threshold slider
        st.subheader("⚙️ Match Sensitivity")
        threshold = st.slider(
            "Cosine Similarity Threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.35,
            step=0.05,
            help="Higher values demand closer wording matches. Lower values are more lenient.",
        )

        st.markdown(
            f"""
            <div class="metric-card">
                <b>Indexed Knowledge Base:</b> {chatbot.get_faq_count()} FAQs<br>
                <b>Active Threshold:</b> {threshold:.2f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Sample Questions
        st.subheader("💡 Example Questions")
        sample_questions = [
            "How do I apply for undergraduate admission?",
            "What are the general admission requirements?",
            "When can I add or drop a class?",
            "Can I pay my tuition in installments?",
            "What if I get sick during final exams?",
            "How do I request an official transcript?",
            "How do I connect to campus Wi-Fi?",
            "Where can I get my student ID card?",
        ]

        for q in sample_questions:
            if st.button(f"👉 {q}", key=f"btn_{q}", use_container_width=True):
                handle_send_message(q, chatbot, threshold)
                st.rerun()

        st.markdown("---")
        # FAQ Categories overview
        st.subheader("📚 Available Topics")
        categories = chatbot.get_categories()
        st.write(", ".join(categories))

        st.markdown("---")
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            initialize_session_state()
            st.rerun()

    # Main Chat View
    st.markdown('<div class="main-title">🎓 Student Support FAQ Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Retrieval-based AI Assistant powered by NLP text normalization, '
        'TF-IDF n-gram vectorization, and Cosine Similarity scoring.</div>',
        unsafe_allow_html=True,
    )

    # Render Chat History
    for msg in st.session_state.messages:
        role = msg["role"]
        avatar = "🎓" if role == "assistant" else "👤"

        with st.chat_message(role, avatar=avatar):
            st.markdown(msg["content"])

            metadata = msg.get("metadata")
            if metadata:
                score = metadata.get("score", 0.0)
                is_fallback = metadata.get("is_fallback", False)
                matched_q = metadata.get("matched_question")
                category = metadata.get("category")

                if is_fallback:
                    st.caption(
                        f"⚠️ *Confidence score: {score:.2f} (Below threshold {threshold:.2f}) — Fallback triggered.*"
                    )
                else:
                    st.caption(
                        f"✅ *Matched category: **{category}** | Confidence: **{score:.2f}** | Matched FAQ: \"{matched_q}\"*"
                    )

    # Chat Input Box
    user_prompt = st.chat_input("Type your question here (e.g. 'How can I pay my tuition fees?')...")
    if user_prompt:
        handle_send_message(user_prompt, chatbot, threshold)
        st.rerun()


if __name__ == "__main__":
    main()

