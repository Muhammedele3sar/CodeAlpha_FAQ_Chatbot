"""Unit and Integration Tests for FAQ Chatbot.

Verifies:
1. NLP preprocessing and edge case sanitization.
2. Direct and alternative question matching.
3. Out-of-domain and unknown question handling.
4. Empty and whitespace-only query handling.
5. Missing or invalid dataset handling.
6. Similarity threshold configuration effects.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure CodeAlpha_FAQ_Chatbot root is on sys.path regardless of execution directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.chatbot import FAQChatbot
from src.preprocessing import TextPreprocessor, preprocess_text
from src.similarity import FAQSimilarityEngine

SAMPLE_FAQS = [
    {
        "id": 101,
        "category": "Admission",
        "question": "How do I apply for undergraduate admission?",
        "alternate_questions": [
            "Where can I submit my admission application?",
            "How to apply for bachelor degree?",
            "Freshman application steps"
        ],
        "answer": "Apply online through the Student Admissions Portal before July 31st."
    },
    {
        "id": 102,
        "category": "Tuition Fees",
        "question": "How can I pay my tuition fees?",
        "alternate_questions": [
            "What payment methods are accepted for tuition?",
            "Can I pay tuition online with credit card?"
        ],
        "answer": "Tuition can be paid online via debit/credit card or through bank wire transfer."
    },
    {
        "id": 103,
        "category": "Technical Support",
        "question": "How do I connect to campus Wi-Fi?",
        "alternate_questions": [
            "How to join university Wi-Fi network?",
            "Campus wireless internet setup"
        ],
        "answer": "Connect to Campus-Secure Wi-Fi using your student email and password."
    }
]


@pytest.fixture
def temp_faq_file(tmp_path: Path) -> Path:
    """Fixture creating a temporary valid FAQ JSON dataset."""
    faq_file = tmp_path / "test_faqs.json"
    with open(faq_file, "w", encoding="utf-8") as f:
        json.dump(SAMPLE_FAQS, f)
    return faq_file


@pytest.fixture
def chatbot(temp_faq_file: Path) -> FAQChatbot:
    """Fixture returning an initialized FAQChatbot instance."""
    return FAQChatbot(dataset_path=temp_faq_file, similarity_threshold=0.35)


class TestPreprocessing:
    """Tests for NLP preprocessing module."""

    def test_clean_text_removes_punctuation_and_lowercases(self):
        preprocessor = TextPreprocessor()
        cleaned = preprocessor.clean_text("Hello, WORLD! How is it going???")
        assert cleaned == "hello world how is it going"

    def test_clean_text_handles_urls_and_emails(self):
        preprocessor = TextPreprocessor()
        cleaned = preprocessor.clean_text("Contact admin@univ.edu or check our website https://univ.edu regarding admissions now.")
        assert "admin@univ.edu" not in cleaned
        assert "https://" not in cleaned
        assert "admissions" in cleaned

    def test_process_removes_stopwords_and_preserves_question_words(self):
        preprocessor = TextPreprocessor(preserve_question_words=True)
        # 'how' should be preserved, while 'is' / 'the' are removed
        processed = preprocessor.process("How is the tuition calculated?")
        tokens = processed.split()
        assert "how" in tokens
        assert "tuition" in tokens
        assert "is" not in tokens
        assert "the" not in tokens

    def test_process_empty_or_invalid_inputs(self):
        assert preprocess_text("") == ""
        assert preprocess_text("   ") == ""
        assert preprocess_text("!!!???.,,") == ""
        assert preprocess_text(None) == ""  # type: ignore


class TestSimilarityEngine:
    """Tests for TF-IDF Vectorization and Cosine Similarity."""

    def test_empty_faqs_engine(self):
        engine = FAQSimilarityEngine()
        engine.build_index([])
        assert not engine.is_fitted
        assert engine.find_best_match("any query") is None

    def test_scoring_returns_high_for_exact_question(self):
        engine = FAQSimilarityEngine()
        engine.build_index(SAMPLE_FAQS)
        match = engine.find_best_match("How do I apply for undergraduate admission?")
        assert match is not None
        assert match.faq_id == 101
        assert match.score > 0.85

    def test_top_k_matches_returns_unique_faqs(self):
        engine = FAQSimilarityEngine()
        engine.build_index(SAMPLE_FAQS)
        matches = engine.get_top_k_matches("admission tuition fees", k=2)
        assert len(matches) <= 2
        faq_ids = [m.faq_id for m in matches]
        assert len(faq_ids) == len(set(faq_ids))


class TestFAQChatbot:
    """Tests for FAQChatbot class and response behavior."""

    def test_exact_primary_question_matching(self, chatbot: FAQChatbot):
        response = chatbot.get_response("How do I apply for undergraduate admission?")
        assert not response.is_fallback
        assert response.faq_id == 101
        assert "Student Admissions Portal" in response.answer
        assert response.confidence_score > 0.70

    def test_alternative_question_matching(self, chatbot: FAQChatbot):
        response = chatbot.get_response("Where can I submit my admission application?")
        assert not response.is_fallback
        assert response.faq_id == 101
        assert response.category == "Admission"

    def test_paraphrased_user_query(self, chatbot: FAQChatbot):
        response = chatbot.get_response("can i pay fees with credit card online?")
        assert not response.is_fallback
        assert response.faq_id == 102
        assert "debit/credit card" in response.answer

    def test_unknown_out_of_domain_question(self, chatbot: FAQChatbot):
        response = chatbot.get_response("What is the recipe for chocolate cake?")
        assert response.is_fallback
        assert "I'm sorry" in response.answer
        assert response.confidence_score < chatbot.similarity_threshold

    def test_empty_and_whitespace_queries(self, chatbot: FAQChatbot):
        r1 = chatbot.get_response("")
        assert r1.is_fallback
        assert "Please enter a question" in r1.answer

        r2 = chatbot.get_response("     ")
        assert r2.is_fallback
        assert "Please enter a question" in r2.answer

    def test_missing_or_corrupt_dataset(self, tmp_path: Path):
        non_existent_file = tmp_path / "does_not_exist.json"
        bot = FAQChatbot(dataset_path=non_existent_file)
        assert bot.get_faq_count() == 0
        resp = bot.get_response("How to register?")
        assert resp.is_fallback
        assert "unavailable" in resp.answer

    def test_similarity_threshold_behavior(self, chatbot: FAQChatbot):
        query = "Tell me about Wi-Fi connection"

        # Low threshold accepts
        chatbot.set_threshold(0.20)
        res_low = chatbot.get_response(query)
        assert not res_low.is_fallback
        assert res_low.faq_id == 103

        # Strict high threshold triggers fallback
        chatbot.set_threshold(0.99)
        res_high = chatbot.get_response(query)
        assert res_high.is_fallback
