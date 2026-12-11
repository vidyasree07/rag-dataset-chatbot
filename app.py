import os
import faiss
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(page_title="RAG Dataset Chatbot", page_icon="📚", layout="wide")

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."
DEFAULT_DATASET_PATH = os.path.join("data", "university_faq.csv")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

SYSTEM_PROMPT = f"""You are a strict dataset-grounded question-answering assistant.
Rules:
1. Answer using ONLY the retrieved context provided below.
2. If the context does not contain the answer, respond with exact text: "{REFUSAL_MESSAGE}"
3. Do not invent facts, extrapolate, or use outside general knowledge.
4. Keep answers clear, concise, and factual based strictly on the context."""


def clean_and_prepare_documents(df: pd.DataFrame) -> tuple[list[str], list[dict]]:
    """Clean missing/duplicate rows and convert each row into a searchable text chunk."""
    cleaned = df.dropna(how="all").drop_duplicates().fillna("")
    documents = []
    metadata = []

    seen = set()
    for idx, row in cleaned.iterrows():
        parts = []
        row_dict = {}
        for col, val in row.items():
            val_str = str(val).strip()
            if val_str:
                parts.append(f"{col}: {val_str}")
                row_dict[col] = val_str
        chunk = " | ".join(parts)
        if chunk and chunk not in seen:
            seen.add(chunk)
            documents.append(chunk)
            metadata.append({"row_index": int(idx) + 1, "fields": row_dict})

    return documents, metadata


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def build_faiss_index(documents: list[str], model: SentenceTransformer):
    """Generate normalized embeddings and store them in a FAISS inner-product index."""
    embeddings = model.encode(
        documents, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def retrieve_top_k(
    query: str,
    documents: list[str],
    metadata: list[dict],
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    top_k: int = 3,
) -> list[dict]:
    """Retrieve top-k most semantically similar records for a user question."""
    query_vec = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, indices = index.search(query_vec, min(top_k, len(documents)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append(
                {
                    "score": float(score),
                    "text": documents[idx],
                    "meta": metadata[idx],
                }
            )
    return results


def generate_grounded_answer(
    query: str,
    retrieved: list[dict],
    api_key: str,
    model_name: str,
    similarity_threshold: float,
) -> str:
    """Send only retrieved context + question to Groq LLM with strict refusal rules."""
    if not retrieved or max(item["score"] for item in retrieved) < similarity_threshold:
        return REFUSAL_MESSAGE

    context_blocks = []
    for i, item in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Source {i} | Row #{item['meta']['row_index']} | Similarity: {item['score']:.3f}]\n{item['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Retrieved Context:\n{context_text}\n\nUser Question: {query}",
            },
        ],
    )
    answer = response.choices[0].message.content.strip()
    return answer if answer else REFUSAL_MESSAGE


# ---------------- SIDEBAR ----------------
st.sidebar.header("Configuration")
groq_api_key = st.sidebar.text_input(
    "Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password"
)
llm_model = st.sidebar.selectbox(
    "Groq LLM Model",
    options=[
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
    ],
    index=0,
)
top_k = st.sidebar.slider("Top-K Retrieved Records", min_value=1, max_value=5, value=3)
threshold = st.sidebar.slider(
    "Minimum Similarity Threshold", min_value=0.10, max_value=0.60, value=0.30, step=0.05
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Custom CSV or JSON Dataset (Optional)", type=["csv", "json"]
)

# ---------------- LOAD DATASET ----------------
try:
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".json"):
            raw_df = pd.read_json(uploaded_file)
        else:
            raw_df = pd.read_csv(uploaded_file)
        dataset_label = uploaded_file.name
    else:
        raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
        dataset_label = "university_faq.csv (Default)"
except Exception as exc:
    st.error(f"Failed to load dataset: {exc}")
    st.stop()

documents, metadata = clean_and_prepare_documents(raw_df)
if not documents:
    st.error("The dataset contains no valid text records after cleaning.")
    st.stop()

embed_model = load_embedding_model()
faiss_index = build_faiss_index(documents, embed_model)

# ---------------- MAIN UI ----------------
st.title("RAG-Based Dataset Chatbot")
st.caption(
    f"Active Dataset: **{dataset_label}** ({len(documents)} cleaned records) | "
    f"Embeddings: `{EMBEDDING_MODEL_NAME}` | Vector DB: `FAISS`"
)

with st.expander("Preview Loaded Dataset"):
    st.dataframe(raw_df, use_container_width=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved Context & Similarity Scores"):
                for s in msg["sources"]:
                    st.markdown(
                        f"- **Row #{s['meta']['row_index']}** (Score: `{s['score']:.3f}`): {s['text']}"
                    )

user_query = st.chat_input("Ask a question strictly based on the dataset...")

if user_query:
    if not groq_api_key:
        st.warning("Please enter your Groq API Key in the left sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching dataset and generating grounded answer..."):
            retrieved_docs = retrieve_top_k(
                user_query, documents, metadata, embed_model, faiss_index, top_k=top_k
            )
            try:
                final_answer = generate_grounded_answer(
                    user_query,
                    retrieved_docs,
                    api_key=groq_api_key,
                    model_name=llm_model,
                    similarity_threshold=threshold,
                )
            except Exception as exc:
                final_answer = f"Error calling Groq API: {exc}"

        st.markdown(final_answer)
        with st.expander("Retrieved Context & Similarity Scores"):
            for s in retrieved_docs:
                st.markdown(
                    f"- **Row #{s['meta']['row_index']}** (Score: `{s['score']:.3f}`): {s['text']}"
                )

    st.session_state.messages.append(
        {"role": "assistant", "content": final_answer, "sources": retrieved_docs}
    )