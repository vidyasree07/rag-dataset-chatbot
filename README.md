# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, Pandas, Sentence Transformers, FAISS, Groq LLMs, and Streamlit. The chatbot answers questions strictly from a supplied CSV/JSON dataset and refuses out-of-dataset questions without hallucinating.

## Architecture

```text
User Question
      │
      ▼
SentenceTransformer (all-MiniLM-L6-v2)
      │
      ▼
FAISS Vector Index (Cosine Similarity / Inner Product)
      │
      ▼
Top-K Relevant Dataset Records + Similarity Threshold Check
      │
      ▼
Groq LLM (temperature=0.0, Strict Grounding Prompt)
      │
      ▼
Grounded Answer / Refusal Message in Streamlit UI
```

## Demo Screenshots

| Screen 1 | Screen 2 |
| --- | --- |
| ![Demo 1](screenshots/01_demo.png) | ![Demo 2](screenshots/02_demo.png) |

| Screen 3 | Screen 4 |
| --- | --- |
| ![Demo 3](screenshots/03_demo.png) | ![Demo 4](screenshots/04_demo.png) |
