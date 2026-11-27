"""FAQ Chatbot Source Package.

This package contains NLP preprocessing, TF-IDF vectorization,
Cosine Similarity search, and the main Chatbot orchestrator.
"""

from .preprocessing import TextPreprocessor, preprocess_text
from .similarity import FAQSimilarityEngine, SimilarityMatch
from .chatbot import FAQChatbot, ChatbotResponse

__all__ = [
    "TextPreprocessor",
    "preprocess_text",
    "FAQSimilarityEngine",
    "SimilarityMatch",
    "FAQChatbot",
    "ChatbotResponse",
]

