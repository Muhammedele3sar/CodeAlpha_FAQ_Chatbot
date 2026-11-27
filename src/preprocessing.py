"""NLP Preprocessing Module.

Cleans and normalizes raw text input using standard Natural Language Processing
(NLP) techniques:
1. Input validation and edge-case handling (empty, non-string, whitespace).
2. Lowercasing (case folding).
3. Punctuation removal and URL / whitespace normalization.
4. Tokenization (word splitting).
5. Stopword filtering (removing frequent, low-information words like 'the', 'is', 'in').
6. Word normalization (Lemmatization via NLTK WordNet / fallback stemming).
"""

from __future__ import annotations

import re
import string
from typing import Iterable, List, Optional

import nltk

# Safe, deterministic fallback stopwords in case NLTK data isn't downloaded yet
_FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
    "does", "doing", "don't", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "just", "me", "more", "most", "my",
    "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "with",
    "would", "you", "your", "yours", "yourself", "yourselves"
}

# Preserve interrogative keywords in FAQ context to differentiate intent
_QUESTION_KEYWORDS_TO_PRESERVE = {"how", "what", "when", "where", "why", "who", "which", "can"}


class TextPreprocessor:
    """Configurable NLP preprocessor for queries and FAQ questions."""

    def __init__(
        self,
        remove_stopwords: bool = True,
        preserve_question_words: bool = True,
        use_lemmatization: bool = True,
        custom_stopwords: Optional[Iterable[str]] = None,
    ) -> None:
        """Initialize the preprocessor and load available NLTK resources safely.

        Args:
            remove_stopwords: Whether to remove common English stopwords.
            preserve_question_words: Whether to retain question words (how, what, etc.).
            use_lemmatization: Whether to apply lemmatization to reduce words to root form.
            custom_stopwords: Optional iterable of additional stop words to filter out.
        """
        self.remove_stopwords = remove_stopwords
        self.preserve_question_words = preserve_question_words
        self.use_lemmatization = use_lemmatization

        self.stopwords = self._load_stopwords()
        if custom_stopwords:
            self.stopwords.update(word.lower() for word in custom_stopwords)

        self.lemmatizer = self._init_lemmatizer()
        self.stemmer = nltk.stem.PorterStemmer()

    def _load_stopwords(self) -> set[str]:
        """Safely load English stopwords from NLTK or fallback to built-in set."""
        try:
            from nltk.corpus import stopwords
            # Try accessing words; will throw LookupError if corpus not downloaded
            stop_set = set(stopwords.words("english"))
        except (LookupError, AttributeError, Exception):
            stop_set = set(_FALLBACK_STOPWORDS)

        if self.preserve_question_words:
            stop_set.difference_update(_QUESTION_KEYWORDS_TO_PRESERVE)

        return stop_set

    def _init_lemmatizer(self):
        """Safely initialize WordNetLemmatizer if available."""
        if not self.use_lemmatization:
            return None
        try:
            from nltk.stem import WordNetLemmatizer
            lemmatizer = WordNetLemmatizer()
            # Test on simple word to verify resource availability
            _ = lemmatizer.lemmatize("running")
            return lemmatizer
        except (LookupError, AttributeError, Exception):
            return None

    def clean_text(self, text: str) -> str:
        """Clean raw text string: normalize casing, remove punctuation and extra spaces.

        Args:
            text: Raw input string.

        Returns:
            Normalized lowercase string with punctuation replaced by whitespace.
        """
        if not isinstance(text, str):
            return ""

        text = text.lower().strip()
        # Replace URLs
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        # Replace emails
        text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", " ", text)
        # Replace punctuation characters with spaces to preserve word separation
        # (e.g. "add/drop" -> "add drop", "e-mail" -> "e mail")
        punctuation_pattern = f"[{re.escape(string.punctuation)}]"
        text = re.sub(punctuation_pattern, " ", text)
        # Collapse multiple whitespace characters into single space
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into a list of word tokens.

        Attempts NLTK word_tokenize with regex word token fallback.

        Args:
            text: Cleaned text string.

        Returns:
            List of word tokens.
        """
        if not text:
            return []

        try:
            tokens = nltk.word_tokenize(text)
        except (LookupError, AttributeError, Exception):
            # Safe and fast regex tokenizer: sequences of alphanumeric chars
            tokens = re.findall(r"\b\w+\b", text)

        return tokens

    def normalize_token(self, token: str) -> str:
        """Normalize an individual word token using lemmatization or stemming.

        Args:
            token: Word token string.

        Returns:
            Root/base form of token.
        """
        if self.lemmatizer is not None:
            try:
                # Try verb, then noun lemmatization
                lemma = self.lemmatizer.lemmatize(token, pos="v")
                if lemma == token:
                    lemma = self.lemmatizer.lemmatize(token, pos="n")
                return lemma
            except Exception:
                pass

        # Fallback to Porter Stemmer
        try:
            return self.stemmer.stem(token)
        except Exception:
            return token

    def process(self, text: str) -> str:
        """Run the full NLP preprocessing pipeline on an input string.

        Args:
            text: Raw input text.

        Returns:
            Preprocessed, space-delimited string ready for TF-IDF vectorization.
        """
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""

        tokens = self.tokenize(cleaned)

        processed_tokens: List[str] = []
        for token in tokens:
            if not token.isalnum():
                continue
            if self.remove_stopwords and token in self.stopwords:
                continue

            normalized = self.normalize_token(token)
            if normalized:
                processed_tokens.append(normalized)

        return " ".join(processed_tokens)


# Global default preprocessor instance for convenient reuse
_DEFAULT_PREPROCESSOR = TextPreprocessor()


def preprocess_text(text: str) -> str:
    """Convenience helper to preprocess text using default settings."""
    return _DEFAULT_PREPROCESSOR.process(text)
