#  CodeAlpha FAQ Chatbot: Retrieval-Based NLP Assistant

An intelligent, retrieval-based FAQ Chatbot built with **Python 3.13**, **NLTK**, **Scikit-learn**, and **Streamlit** for the **CodeAlpha Artificial Intelligence Internship**.

This project demonstrates classical Natural Language Processing (NLP) and Information Retrieval (IR) algorithms — eliminating reliance on paid external APIs or generative large language models (LLMs).

---

## 📑 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Technologies & Libraries Used](#-technologies--libraries-used)
- [Project Architecture & Directory Structure](#-project-architecture--directory-structure)
- [How the Chatbot Works](#-how-the-chatbot-works)
- [Educational Deep Dive: Core Concepts & Algorithms](#-educational-deep-dive-core-concepts--algorithms)
  - [1. Text Preprocessing & NLP Pipeline](#1-text-preprocessing--nlp-pipeline)
  - [2. TF-IDF Vectorization](#2-tf-idf-vectorization)
  - [3. Cosine Similarity Geometric Scoring](#3-cosine-similarity-geometric-scoring)
  - [4. Confidence Thresholding & Fallback Handling](#4-confidence-thresholding--fallback-handling)
- [Installation & Environment Setup](#-installation--environment-setup)
- [How to Run the Application](#-how-to-run-the-application)
- [Running Automated Unit Tests](#-running-automated-unit-tests)
- [Example Queries & Expected Behavior](#-example-queries--expected-behavior)
- [Future Improvements](#-future-improvements)
- [License & Author](#-license--author)

---

##  Project Overview

University and college administration receives thousands of recurring student questions regarding admissions, course add/drop deadlines, tuition fees, final exams, transcript ordering, and IT services.

This chatbot functions as a **Retrieval-Based FAQ Assistant** that:
1. Ingests student inquiries in natural language.
2. Applies a rigorous text preprocessing pipeline (lowercasing, punctuation stripping, tokenization, stopword filtering, lemmatization/stemming).
3. Projects both stored FAQs and user queries into a shared n-gram TF-IDF mathematical vector space.
4. Computes the geometric **Cosine Similarity** between the user's inquiry and the indexed FAQs.
5. Emits the most accurate pre-curated answer when confidence exceeds a threshold, or returns a polite, helpful fallback response if the question is ambiguous or out-of-domain.

---

##  Key Features

- **Domain-Specific Knowledge Base:** 32 comprehensive university support FAQs covering Admissions, Course Registration, Tuition & Financial Aid, Exams & Grade Appeals, Schedules, Official Certificates, Technical/IT Support, and Student Life.
- **Multiple Question Phrasings:** Each FAQ incorporates primary questions, alternative phrasing variations, and conversational synonyms.
- **Robust NLP Pipeline:** Handles edge cases such as empty input, punctuation-only strings, uppercase text, email addresses, and URLs.
- **Interrogative Word Preservation:** Intelligently retains key question interrogatives (`how`, `what`, `when`, `where`, `why`, `who`) so that distinct questions with similar nouns are accurately differentiated.
- **Configurable Sensitivity Threshold:** Dynamic similarity threshold slider in the Streamlit UI to balance precision vs. recall.
- **Modern Responsive Chat Interface:** Streamlit-powered chat with message history, bot avatar, category badges, real-time confidence score inspection, and sample question triggers.
- **100% Offline & Open-Source:** Strictly zero paid APIs or black-box LLMs used.

---

## 🛠️ Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| **Python 3.13** | Core programming language runtime |
| **NLTK (Natural Language Toolkit)** | Tokenization, English stopwords corpus, WordNet lemmatizer, and Porter stemmer |
| **Scikit-learn** | `TfidfVectorizer` (sublinear term frequency scaling, n-grams, L2 normalization) and `cosine_similarity` |
| **NumPy** | Vector and array operations |
| **Streamlit** | Interactive web dashboard and reactive chat interface |
| **Pytest** | Automated unit testing framework |
| **JSON** | Hierarchical FAQ knowledge base storage |

---

##  Project Architecture & Directory Structure

```text
CodeAlpha_FAQ_Chatbot/
├── data/
│   └── faqs.json               # Knowledge base containing 32 categorized university FAQs
├── src/
│   ├── __init__.py             # Module exports
│   ├── preprocessing.py        # Text cleaning, tokenization, stopwords, lemmatization/stemming
│   ├── similarity.py           # TF-IDF vectorization and Cosine Similarity calculation
│   └── chatbot.py              # Orchestration, threshold filtering, and fallback dispatch
├── tests/
│   └── test_chatbot.py         # Automated Pytest suite (14 passing tests)
├── app.py                      # Interactive Streamlit web interface
├── requirements.txt            # Dependency list
├── README.md                   # Complete documentation
└── .gitignore                  # Git exclusions for Python & virtual environments
```

---

##  How the Chatbot Works

```mermaid
flowchart TD
    A["User submits question<br>(e.g. 'Can I pay fees with credit card?')"] --> B["NLP Preprocessing<br>(clean, tokenize, remove stopwords, stem/lemmatize)"]
    B --> C["TF-IDF Vectorizer<br>(Transform query into 1D numerical vector)"]
    D["faqs.json Knowledge Base<br>(32 FAQs + alternative questions)"] --> E["Indexed TF-IDF Matrix<br>(Pre-fitted across all FAQ phrases)"]
    C & E --> F["Cosine Similarity Engine<br>(Compute dot product & angle against all FAQ vectors)"]
    F --> G{"Max Similarity Score &ge; Threshold?<br>(Default: 0.35)"}
    G -- "Yes (Confident Match)" --> H["Return Curated FAQ Answer<br>Display Matched Question & Category"]
    G -- "No (Unknown / Ambiguous)" --> I["Return Friendly Fallback Message<br>Suggest Related Topics & IT Helpdesk"]
```

---

##  Educational Deep Dive: Core Concepts & Algorithms

### 1. Text Preprocessing & NLP Pipeline
Computers cannot interpret raw characters semantically without normalization. Our `src/preprocessing.py` implements a 5-step pipeline:

- **Case Folding (`.lower()`):** Converts all characters to lowercase so `"Tuition"`, `"TUITION"`, and `"tuition"` are treated as identical tokens.
- **Punctuation & Noise Removal:** Strips symbols (`?`, `!`, `,`, `$`) and converts punctuation slashes to whitespace (`"add/drop"` $\rightarrow$ `"add drop"`).
- **Tokenization:** Breaks the sentence into discrete atomic word units (`["how", "can", "i", "pay", "tuition"]`).
- **Stopword Filtering:** Removes high-frequency grammatical glue words (`"is"`, `"the"`, `"at"`, `"of"`). Crucially, our preprocessor preserves question words (`"how"`, `"when"`, `"where"`, `"what"`) because in question answering, `"When are exams?"` and `"Where are exams?"` have completely different answers.
- **Normalization (Lemmatization / Stemming):** Reduces inflected words to their root forms (`"paying"` $\rightarrow$ `"pay"`, `"applications"` $\rightarrow$ `"applic"`). This ensures morphological variations match the stored FAQs.

### 2. TF-IDF Vectorization
**TF-IDF** stands for **Term Frequency - Inverse Document Frequency**. It converts text into meaningful numerical vectors by weighting words based on their specificity:

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$

- **Term Frequency ($\text{TF}$):** How often term $t$ appears in the current document $d$. In our engine, we use sublinear TF scaling ($1 + \log(\text{TF})$) to prevent repetitive terms from dominating.
- **Inverse Document Frequency ($\text{IDF}$):** Measures how rare or common a word is across all documents:
  
$$\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + \text{DF}(t)}\right) + 1$$

A word appearing in every question (like `"student"`) receives a low IDF weight, whereas rare domain words (like `"wifi"`, `"transcript"`, or `"scholarship"`) receive high weights.

### 3. Cosine Similarity Geometric Scoring
Once the query vector $\vec{q}$ and FAQ document vectors $\vec{d}_i$ exist in high-dimensional vector space, **Cosine Similarity** measures the cosine of the angle $\theta$ between them:

$$\text{Cosine Similarity}(\vec{q}, \vec{d}) = \cos(\theta) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\|_2 \|\vec{d}\|_2} = \frac{\sum_{i=1}^n q_i d_i}{\sqrt{\sum_{i=1}^n q_i^2} \sqrt{\sum_{i=1}^n d_i^2}}$$

- **Score = 1.0:** The vectors point in the identical direction (exact semantic alignment).
- **Score = 0.0:** The vectors are orthogonal (they share zero vocabulary terms).
- Cosine similarity evaluates angle rather than vector length, so a short user query can match a longer FAQ formulation accurately without penalty.

### 4. Confidence Thresholding & Fallback Handling
If a user asks an out-of-domain question (e.g. `"What is the capital of France?"`), the similarity score will be $0.0$ or below our threshold (default $\tau = 0.35$). The chatbot then safely executes its fallback routine, shielding the user from misleading hallucinations.

---

##  Installation & Environment Setup

### Prerequisites
- Python 3.10+ (Tested on **Python 3.13**)
- Git

### Step-by-Step Setup

1. **Open your terminal / PowerShell** and navigate to the project directory:
   ```powershell
   cd CodeAlpha_FAQ_Chatbot
   ```

2. **Activate the Virtual Environment**:
   - On Windows (PowerShell):
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - On Windows (CMD):
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   - On Linux / macOS:
     ```bash
     source venv/bin/activate
     ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

##  How to Run the Application

Launch the Streamlit web interface with:

```powershell
streamlit run app.py
```

Streamlit will print the local server URL (typically `http://localhost:8501`). Open this URL in any web browser to chat with the bot.

---

##  Running Automated Unit Tests

A comprehensive Pytest test suite is provided in [`tests/test_chatbot.py`](file:///c:/Users/mohamed_nor/OneDrive/Desktop/CodeAlpha-AI-Internship/CodeAlpha_FAQ_Chatbot/tests/test_chatbot.py), covering:
- Text cleaning, punctuation removal, and URL/email filtering.
- Stopword stripping and question word preservation.
- Exact and alternative FAQ matching.
- Paraphrased queries and vocabulary variations.
- Out-of-domain questions and fallback triggering.
- Empty or whitespace-only inputs.
- Non-existent or corrupted dataset files.
- Dynamic threshold adjustment behavior.

Run the test suite with:

```powershell
pytest tests -v
```

**Expected output:**
```text
tests/test_chatbot.py::TestPreprocessing::test_clean_text_removes_punctuation_and_lowercases PASSED
tests/test_chatbot.py::TestPreprocessing::test_clean_text_handles_urls_and_emails PASSED
tests/test_chatbot.py::TestPreprocessing::test_process_removes_stopwords_and_preserves_question_words PASSED
tests/test_chatbot.py::TestPreprocessing::test_process_empty_or_invalid_inputs PASSED
tests/test_chatbot.py::TestSimilarityEngine::test_empty_faqs_engine PASSED
tests/test_chatbot.py::TestSimilarityEngine::test_scoring_returns_high_for_exact_question PASSED
tests/test_chatbot.py::TestSimilarityEngine::test_top_k_matches_returns_unique_faqs PASSED
tests/test_chatbot.py::TestFAQChatbot::test_exact_primary_question_matching PASSED
tests/test_chatbot.py::TestFAQChatbot::test_alternative_question_matching PASSED
tests/test_chatbot.py::TestFAQChatbot::test_paraphrased_user_query PASSED
tests/test_chatbot.py::TestFAQChatbot::test_unknown_out_of_domain_question PASSED
tests/test_chatbot.py::TestFAQChatbot::test_empty_and_whitespace_queries PASSED
tests/test_chatbot.py::TestFAQChatbot::test_missing_or_corrupt_dataset PASSED
tests/test_chatbot.py::TestFAQChatbot::test_similarity_threshold_behavior PASSED

============================= 14 passed in ~4s =============================
```

---

##  Example Queries & Expected Behavior

| User Query | Matched Category | Confidence Score | Result |
|---|---|---|---|
| `"How do I apply for undergraduate admission?"` | Admission | ~1.00 | Returns portal URL & deadline requirements |
| `"Can I pay my tuition in installments?"` | Tuition Fees | ~0.84 | Explains the 3-installment (40%-30%-30%) payment plan |
| `"What if I get sick during final exams?"` | Exams | ~0.76 | Explains 48-hour medical excuse submission policy |
| `"How do I connect to campus Wi-Fi?"` | Technical Support | ~0.95 | Provides instructions for `Campus-Secure` and `eduroam` |
| `"How do I order my official transcript?"` | Certificates | ~0.72 | Explains e-transcript ordering via portal |
| `"How to make chocolate pancakes?"` | None (Out of domain) | 0.00 (< 0.35) | Friendly Fallback: Prompts for academic/student queries |
| `""` (Empty string) | None | 0.00 | Friendly guidance prompt |

---

##  Future Improvements

1. **Dense Vector Embeddings:** Integrate local sentence embeddings (e.g. `sentence-transformers` / `all-MiniLM-L6-v2`) for deeper semantic similarity.
2. **Typo / Levenshtein Distance Correction:** Add fuzzy matching for common student typos (e.g. `"tution"` $\rightarrow$ `"tuition"`).
3. **Multi-turn Context Memory:** Retain conversational state across multiple turns for clarifying follow-up queries.
4. **Multilingual Support:** Extend preprocessing to Arabic, French, or Spanish using language-specific stopword lexicons.
5. **Admin Portal:** Add a Streamlit administrative tab to add, edit, or remove FAQs directly from the web interface.

---

##  Author & Acknowledgments

- **Intern:** Mohamed Nor
- **Program:** CodeAlpha Artificial Intelligence Internship
- **Project:** FAQ Chatbot using NLP, TF-IDF, and Cosine Similarity

