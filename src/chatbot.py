"""Chatbot Orchestrator Module.

Coordinates dataset loading, text preprocessing, similarity computation,
confidence thresholding, and response generation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .preprocessing import TextPreprocessor
from .similarity import FAQSimilarityEngine, SimilarityMatch

DEFAULT_SIMILARITY_THRESHOLD = 0.35
DEFAULT_FALLBACK_MESSAGE = (
    "I'm sorry, but I couldn't find a sufficiently relevant answer in the FAQ database. "
    "Could you please rephrase your question or ask about admissions, course registration, "
    "tuition fees, exams, certificates, or technical support? You may also reach our IT Helpdesk "
    "at ithelpdesk@univ.edu."
)


@dataclass
class ChatbotResponse:
    """Encapsulates the response produced by the FAQ chatbot."""

    user_query: str
    answer: str
    is_fallback: bool
    confidence_score: float
    matched_question: Optional[str] = None
    category: Optional[str] = None
    faq_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary."""
        return {
            "user_query": self.user_query,
            "answer": self.answer,
            "is_fallback": self.is_fallback,
            "confidence_score": round(self.confidence_score, 4),
            "matched_question": self.matched_question,
            "category": self.category,
            "faq_id": self.faq_id,
        }


class FAQChatbot:
    """Retrieval-Based FAQ Chatbot using TF-IDF and Cosine Similarity."""

    def __init__(
        self,
        dataset_path: Optional[Union[str, Path]] = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        fallback_message: str = DEFAULT_FALLBACK_MESSAGE,
        preprocessor: Optional[TextPreprocessor] = None,
    ) -> None:
        """Initialize the FAQ Chatbot.

        Args:
            dataset_path: Path to the JSON FAQ dataset.
            similarity_threshold: Minimum cosine similarity score required to accept a match.
            fallback_message: Message to show when no match meets the threshold.
            preprocessor: Custom TextPreprocessor instance.
        """
        self.dataset_path = Path(dataset_path) if dataset_path else None
        self.similarity_threshold = float(similarity_threshold)
        self.fallback_message = fallback_message

        self.preprocessor = preprocessor or TextPreprocessor()
        self.similarity_engine = FAQSimilarityEngine(preprocessor=self.preprocessor)
        self.faqs: List[Dict[str, Any]] = []

        if self.dataset_path:
            self.load_faqs(self.dataset_path)

    def load_faqs(self, dataset_path: Union[str, Path]) -> bool:
        """Load FAQs from JSON file and build the search index.

        Args:
            dataset_path: Path to JSON file.

        Returns:
            True if FAQs were successfully loaded and indexed, False otherwise.
        """
        path = Path(dataset_path)
        if not path.exists():
            self.faqs = []
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                self.faqs = data
            elif isinstance(data, dict) and "faqs" in data:
                self.faqs = data["faqs"]
            else:
                self.faqs = []

            self.dataset_path = path
            self.similarity_engine.build_index(self.faqs)
            return True
        except (json.JSONDecodeError, OSError, ValueError):
            self.faqs = []
            return False

    def set_threshold(self, threshold: float) -> None:
        """Update the minimum similarity threshold.

        Args:
            threshold: Value between 0.0 and 1.0.
        """
        self.similarity_threshold = max(0.0, min(1.0, float(threshold)))

    def get_categories(self) -> List[str]:
        """Return unique sorted FAQ categories available in the dataset."""
        categories = {faq.get("category", "General") for faq in self.faqs if "category" in faq}
        return sorted(categories)

    def get_faq_count(self) -> int:
        """Return the number of FAQs in memory."""
        return len(self.faqs)

    def get_response(self, user_query: str) -> ChatbotResponse:
        """Process user input and return the best matching FAQ answer or fallback.

        Args:
            user_query: Raw user message.

        Returns:
            ChatbotResponse with answer, confidence score, and metadata.
        """
        # Edge case: empty or whitespace-only query
        if not user_query or not user_query.strip():
            return ChatbotResponse(
                user_query=user_query,
                answer="Please enter a question so I can assist you.",
                is_fallback=True,
                confidence_score=0.0,
            )

        # Edge case: no FAQs loaded in index
        if not self.faqs or not self.similarity_engine.is_fitted:
            return ChatbotResponse(
                user_query=user_query,
                answer="The FAQ knowledge base is currently empty or unavailable.",
                is_fallback=True,
                confidence_score=0.0,
            )

        # Compute cosine similarity
        best_match: Optional[SimilarityMatch] = self.similarity_engine.find_best_match(user_query)

        # Check threshold
        if best_match is None or best_match.score < self.similarity_threshold:
            score = best_match.score if best_match else 0.0
            return ChatbotResponse(
                user_query=user_query,
                answer=self.fallback_message,
                is_fallback=True,
                confidence_score=score,
                matched_question=best_match.question if best_match else None,
                category=best_match.category if best_match else None,
                faq_id=best_match.faq_id if best_match else None,
            )

        # Return successful high-confidence match
        return ChatbotResponse(
            user_query=user_query,
            answer=best_match.answer,
            is_fallback=False,
            confidence_score=best_match.score,
            matched_question=best_match.question,
            category=best_match.category,
            faq_id=best_match.faq_id,
        )

