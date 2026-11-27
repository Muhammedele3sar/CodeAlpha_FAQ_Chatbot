# 🤖 FAQ Chatbot
### Intelligent FAQ Retrieval System Using Natural Language Processing

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Streamlit-FF4B4B.svg)
![NLP](https://img.shields.io/badge/Domain-NLP-purple.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**FAQ Chatbot** is an intelligent question-answering application developed as part of the **CodeAlpha Artificial Intelligence Internship**.

The project uses Natural Language Processing (NLP) and information retrieval techniques to understand user questions and identify the most relevant answers from a predefined FAQ knowledge base.

It combines text preprocessing, TF-IDF vectorization, and cosine similarity to match user queries with stored questions through an interactive Streamlit interface.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [How It Works](#-how-it-works)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Testing](#-testing)
- [Technical Concepts](#-technical-concepts)
- [Technical Interview Q&A](#-technical-interview-qa)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🌟 Project Overview

Frequently Asked Questions systems provide users with quick access to information without requiring manual support.

Traditional FAQ systems often depend on exact keyword matching, which can fail when users express the same question using different words.

This project addresses that limitation through an NLP-based retrieval approach.

Instead of generating answers freely, the chatbot compares the user's question against a structured FAQ dataset and retrieves the most relevant stored response.

The application is designed around three main stages:

1. **Text Preprocessing:** Normalize and prepare user input for comparison.
2. **Question Matching:** Convert questions into numerical representations and calculate similarity.
3. **Answer Retrieval:** Return the answer associated with the best matching FAQ when the similarity score meets the configured threshold.

---

## ✨ Key Features

### Natural Language Processing

- Text normalization and preprocessing.
- Tokenization and stop-word handling where applicable.
- Consistent text representation for comparison.
- Processing of user questions before retrieval.

### Intelligent Question Matching

- TF-IDF vectorization.
- Cosine similarity scoring.
- Ranking candidate FAQ questions by relevance.
- Configurable similarity threshold.
- Fallback response when no suitable match is found.

### FAQ Knowledge Base

- Structured FAQ dataset stored in JSON.
- Separation between chatbot logic and FAQ content.
- Easy extension by adding new questions and answers.

### Interactive User Interface

- Streamlit-based chat interface.
- User-friendly question and answer interaction.
- Clear responses for matched and unmatched questions.

---

## ⚙️ How It Works

The chatbot follows a retrieval-based NLP pipeline.

```text
              User Question
                    |
                    v
             Text Preprocessing
                    |
                    v
             TF-IDF Vectorization
                    |
                    v
          Cosine Similarity Calculation
                    |
                    v
           Similarity Score Ranking
                    |
                    v
            Threshold Evaluation
                    |
             +------+------+
             |             |
          Match Found   No Match
             |             |
             v             v
        Retrieve FAQ    Fallback
           Answer       Response
             |             |
             +------+------+
                    |
                    v
             Display Response
```

### Processing Steps

1. The user submits a question through the Streamlit interface.
2. The chatbot preprocesses the input text.
3. The question is transformed into a TF-IDF vector.
4. Cosine similarity is calculated against the stored FAQ questions.
5. The most relevant candidate is selected.
6. The similarity score is compared with the configured threshold.
7. The chatbot returns the corresponding answer or a fallback response.

---

## 🏛️ System Architecture

The application separates the user interface, NLP processing, similarity calculation, and FAQ data.

| Component | Responsibility |
|---|---|
| `app.py` | Streamlit application and user interaction |
| `chatbot.py` | Main chatbot processing and answer retrieval |
| `preprocessing.py` | Text preprocessing operations |
| `similarity.py` | TF-IDF and similarity calculations |
| `faqs.json` | Structured FAQ questions and answers |
| `test_chatbot.py` | Automated chatbot tests |

This modular structure makes the application easier to maintain, test, and extend.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| NLTK | Natural Language Processing utilities |
| Scikit-learn | TF-IDF vectorization and similarity calculations |
| NumPy | Numerical operations |
| JSON | FAQ knowledge-base storage |
| Pytest | Automated testing |

---

## 📁 Project Structure

```text
CodeAlpha_FAQ_Chatbot/
│
├── data/
│   └── faqs.json
│
├── src/
│   ├── __init__.py
│   ├── chatbot.py
│   ├── preprocessing.py
│   └── similarity.py
│
├── tests/
│   └── test_chatbot.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Installation

### Prerequisites

- Python 3.13 or a compatible Python version.
- pip package manager.
- Git (optional).

### 1. Clone the Repository

```bash
git clone https://github.com/Muhammedele3sar/CodeAlpha_FAQ_Chatbot.git
```

### 2. Navigate to the Project

```bash
cd CodeAlpha_FAQ_Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD:**

```cmd
venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 💻 Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal. The default Streamlit address is:

```text
http://localhost:8501
```

---

## 🧪 Testing

The project includes automated tests for chatbot behavior and question-answer retrieval.

Run the test suite:

```bash
pytest tests -v
```

The tests are intended to cover important chatbot behavior, including question processing, matching, and response handling.

---

## 🧠 Technical Concepts

### 1. Natural Language Processing

NLP techniques help transform raw user input into a normalized representation that can be processed by the matching system.

Preprocessing reduces irrelevant textual differences and helps improve question comparison.

### 2. TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) converts text into numerical feature vectors.

It gives higher importance to terms that are informative within a document while reducing the relative importance of terms that appear frequently across the dataset.

### 3. Cosine Similarity

Cosine similarity measures the angle between two numerical vectors.

\[
\text{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

A higher score indicates greater similarity between the user's question and a stored FAQ question.

### 4. Retrieval-Based Chatbots

Unlike generative chatbots, this project retrieves an existing answer from a predefined knowledge base.

This approach provides controlled responses and avoids generating unsupported answers outside the available FAQ content.

### 5. Similarity Threshold

A configurable threshold determines whether a candidate match is relevant enough to return.

If the best candidate does not meet the threshold, the chatbot provides a fallback response instead of returning a potentially incorrect answer.

---

## 🎓 Technical Interview Q&A

### Q1: What is the difference between a retrieval-based chatbot and a generative chatbot?

**Answer:**

A retrieval-based chatbot selects an answer from an existing knowledge base, while a generative chatbot creates new responses using a language model.

This project uses retrieval to keep responses tied to predefined FAQ content.

### Q2: Why use TF-IDF?

**Answer:**

TF-IDF transforms textual questions into numerical vectors that represent term importance. These vectors allow the chatbot to compare questions mathematically.

### Q3: What is cosine similarity?

**Answer:**

Cosine similarity measures the similarity between two vectors based on the cosine of the angle between them. It is commonly used in information retrieval and text matching.

### Q4: Why is a similarity threshold important?

**Answer:**

The threshold prevents the chatbot from returning answers when the best candidate is not sufficiently relevant. It provides a fallback mechanism for unsupported or unrelated questions.

### Q5: Why use a JSON knowledge base?

**Answer:**

JSON provides a simple structured format for storing FAQ questions and answers. It allows the knowledge base to be updated independently from the chatbot's processing logic.

---

## 🔮 Future Improvements

Potential enhancements include:

1. Semantic search using sentence embeddings.
2. Multilingual FAQ support.
3. Admin interface for managing FAQ entries.
4. Database integration for larger knowledge bases.
5. Conversation context and follow-up question handling.
6. Analytics for frequently asked and unanswered questions.

---

## 👤 Author & Acknowledgments

**Mohamed Nor**

- **Program:** CodeAlpha Artificial Intelligence Internship
- **Project:** FAQ Chatbot
- **Track:** Artificial Intelligence
- **Submission Period:** November – December 2026

Developed as part of the CodeAlpha AI Internship, demonstrating practical NLP, information retrieval, Python development, and automated testing.

---

## 📄 License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file if included in the repository.