# Student Query Knowledge Agent

A local, zero-API-key student support knowledge agent built with Python, Streamlit, and scikit-learn. It retrieves answers to student queries using TF-IDF vectorization (unigrams + bigrams) blended with lexical tag/question overlap and cosine similarity, complete with confidence-based escalation flags and session analytics.

## Features
- **Instant Query Retrieval:** Top-K semantic/lexical matching with category filtering and quick-test prompts.
- **Escalation Guardrails:** Configurable confidence threshold flags low-similarity questions for human advisor handoff.
- **Live Knowledge Base Management:** Upload custom CSV knowledge bases, add new FAQ entries during a session, reset to sample data, and export CSVs.
- **Session Analytics:** Category distribution charts, auto-resolved rate KPIs, and a live query log.

## Tech Stack
- **Python 3.10+**
- **Streamlit** (interactive UI)
- **pandas & numpy** (data handling & scoring)
- **scikit-learn** (`TfidfVectorizer`, `cosine_similarity`)

## Project Structure
```text
student_query_knowledge_agent/
├── app.py                  # Streamlit application entry point
├── knowledge_agent.py      # TF-IDF retrieval engine, validation, and helpers
├── requirements.txt        # Open-source Python dependencies
├── README.md               # Project documentation
└── data/
    └── student_faqs.csv    # Ready-to-run sample student FAQ dataset (24 entries)
```

## Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
