"""TF-IDF and Cosine Similarity Engine.

Converts FAQ questions into TF-IDF vector space, indexes both primary and alternate
question variations, and scores incoming user queries against the index using
Cosine Similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import TextPreprocessor, preprocess_text


@dataclass
class SimilarityMatch:
    """Represents the best matching FAQ result."""

    faq_id: int
    category: str
    question: str
    matched_phrase: str
    answer: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert match object into serializable dictionary."""
        return {
            "faq_id": self.faq_id,
            "category": self.category,
            "question": self.question,
            "matched_phrase": self.matched_phrase,
            "answer": self.answer,
            "score": round(self.score, 4),
        }


class FAQSimilarityEngine:
    """Vectorizes text documents using TF-IDF and computes Cosine Similarity."""

    def __init__(
        self,
        preprocessor: Optional[TextPreprocessor] = None,
        ngram_range: Tuple[int, int] = (1, 2),
    ) -> None:
        """Initialize the similarity engine.

        Args:
            preprocessor: Custom TextPreprocessor instance (or default if None).
            ngram_range: Lower and upper boundary of range of n-values for n-grams.
                         (1, 2) extracts unigrams and bigrams for better contextual matching.
        """
        self.preprocessor = preprocessor or TextPreprocessor()
        self.ngram_range = ngram_range

        # We fit TF-IDF on preprocessed corpus
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            norm="l2",
            sublinear_tf=True,
        )

        # Mapping data
        self.raw_corpus: List[str] = []
        self.preprocessed_corpus: List[str] = []
        self.entry_mapping: List[Dict[str, Any]] = []
        self.tfidf_matrix = None
        self.is_fitted: bool = False

    def build_index(self, faqs: List[Dict[str, Any]]) -> None:
        """Build and fit TF-IDF index across all FAQs and their alternate questions.

        Args:
            faqs: List of FAQ dictionaries containing id, category, question,
                  alternate_questions, and answer.
        """
        self.raw_corpus.clear()
        self.preprocessed_corpus.clear()
        self.entry_mapping.clear()
        self.is_fitted = False
        self.tfidf_matrix = None

        if not faqs:
            return

        for faq in faqs:
            primary_question = faq.get("question", "")
            if not primary_question:
                continue

            # Add primary question
            all_questions = [primary_question]
            # Add all alternative question phrasings
            alt_questions = faq.get("alternate_questions", [])
            if isinstance(alt_questions, list):
                all_questions.extend(alt_questions)

            for q in all_questions:
                if not isinstance(q, str) or not q.strip():
                    continue

                processed_q = self.preprocessor.process(q)
                # Keep index aligned even if a very short query collapses
                # by falling back to cleaned version if processed is empty
                if not processed_q:
                    processed_q = self.preprocessor.clean_text(q)

                self.raw_corpus.append(q)
                self.preprocessed_corpus.append(processed_q)
                self.entry_mapping.append(faq)

        if not self.preprocessed_corpus:
            return

        # Fit vectorizer on all preprocessed FAQ sentences
        self.tfidf_matrix = self.vectorizer.fit_transform(self.preprocessed_corpus)
        self.is_fitted = True

    def find_best_match(self, query: str) -> Optional[SimilarityMatch]:
        """Find the most similar FAQ for a given user query.

        Args:
            query: Raw user query string.

        Returns:
            SimilarityMatch instance containing the highest-scoring FAQ and its score,
            or None if engine is not fitted or input is completely invalid.
        """
        if not self.is_fitted or self.tfidf_matrix is None or not query:
            return None

        # Preprocess the user query using the exact same pipeline
        processed_query = self.preprocessor.process(query)
        if not processed_query:
            processed_query = self.preprocessor.clean_text(query)

        if not processed_query:
            return None

        # Transform query into the learned TF-IDF feature space
        query_vector = self.vectorizer.transform([processed_query])

        # If query contains only out-of-vocabulary terms, query_vector will be all zeros
        if query_vector.nnz == 0:
            return None

        # Compute cosine similarity between the query vector and all FAQ vectors
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        best_index = int(np.argmax(similarity_scores))
        best_score = float(similarity_scores[best_index])

        matched_faq = self.entry_mapping[best_index]
        matched_phrase = self.raw_corpus[best_index]

        return SimilarityMatch(
            faq_id=int(matched_faq.get("id", -1)),
            category=str(matched_faq.get("category", "General")),
            question=str(matched_faq.get("question", "")),
            matched_phrase=matched_phrase,
            answer=str(matched_faq.get("answer", "")),
            score=best_score,
        )

    def get_top_k_matches(self, query: str, k: int = 3) -> List[SimilarityMatch]:
        """Get the top K highest scoring distinct FAQs for a query.

        Useful for presenting related questions or debugging scores.

        Args:
            query: User query string.
            k: Maximum number of matches to return.

        Returns:
            List of SimilarityMatch objects sorted by score descending.
        """
        if not self.is_fitted or self.tfidf_matrix is None or not query:
            return []

        processed_query = self.preprocessor.process(query)
        if not processed_query:
            processed_query = self.preprocessor.clean_text(query)

        if not processed_query:
            return []

        query_vector = self.vectorizer.transform([processed_query])
        if query_vector.nnz == 0:
            return []

        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        sorted_indices = np.argsort(similarity_scores)[::-1]

        results: List[SimilarityMatch] = []
        seen_faq_ids = set()

        for idx in sorted_indices:
            score = float(similarity_scores[idx])
            if score <= 0.0:
                break

            matched_faq = self.entry_mapping[idx]
            faq_id = int(matched_faq.get("id", -1))

            # Avoid duplicates when multiple alternate phrases of the same FAQ score high
            if faq_id in seen_faq_ids:
                continue

            seen_faq_ids.add(faq_id)
            results.append(
                SimilarityMatch(
                    faq_id=faq_id,
                    category=str(matched_faq.get("category", "General")),
                    question=str(matched_faq.get("question", "")),
                    matched_phrase=self.raw_corpus[idx],
                    answer=str(matched_faq.get("answer", "")),
                    score=score,
                )
            )

            if len(results) >= k:
                break

        return results

