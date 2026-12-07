import streamlit as st
import fitz
import hashlib
import numpy as np
import ollama

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

st.set_page_config(page_title="Government Scheme Assistance", page_icon="📚")
st.title("Government Scheme Assistance")
st.caption("Upload a scholarship PDF and ask questions about its contents.")

MODEL_NAME = "intfloat/multilingual-e5-large"
LLM_NAME = "llama3.2:3b"
TOP_K = 5


@st.cache_resource
def load_embedding_model():
    return TextEmbedding(model_name=MODEL_NAME)


def extract_chunks(pdf_bytes):
    chunks = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            words = page.get_text().split()
            start = 0
            while start < len(words):
                text = " ".join(words[start:start + 300])
                if text.strip():
                    chunks.append({"text": text, "page": page_num})
                if start + 300 >= len(words):
                    break
                start += 250
    return chunks


uploaded = st.file_uploader("Upload scheme guidelines (PDF)", type=["pdf"])

if uploaded:
    pdf_bytes = uploaded.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.get("file_hash") != file_hash:
        st.session_state.file_hash = file_hash
        st.session_state.messages = []
        st.session_state.client = None

        with st.spinner("Reading PDF and indexing its text..."):
            chunks = extract_chunks(pdf_bytes)

            if not chunks:
                st.error("No readable text found. This PDF may require OCR.")
                st.stop()

            embedding_model = load_embedding_model()
            vectors = []
            texts = ["passage: " + c["text"] for c in chunks]

            for i in range(0, len(texts), 4):
                batch = texts[i:i + 4]
                vectors.extend(embedding_model.passage_embed(batch))

            client = QdrantClient(":memory:")
            collection = "uploaded_scheme"

            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]),
                    distance=models.Distance.COSINE
                )
            )

            client.upsert(
                collection_name=collection,
                points=[
                    models.PointStruct(
                        id=i,
                        vector=np.asarray(vectors[i]).tolist(),
                        payload=chunks[i]
                    )
                    for i in range(len(chunks))
                ]
            )

            st.session_state.client = client
            st.session_state.chunks_count = len(chunks)

    st.success(f"PDF indexed: {uploaded.name} ({st.session_state.chunks_count} chunks)")

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask about eligibility, income limits, benefits...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Finding evidence and generating an answer..."):
                    embedding_model = load_embedding_model()
                    query_vector = list(
                        embedding_model.query_embed("query: " + question)
                    )[0].tolist()

                    results = st.session_state.client.query_points(
                        collection_name="uploaded_scheme",
                        query=query_vector,
                        limit=TOP_K,
                        with_payload=True
                    ).points

                    if not results:
                        answer = "I couldn't find relevant information in this PDF."
                    else:
                        context = "\n\n".join(
                            f"[Page {r.payload['page']}]\n{r.payload['text']}"
                            for r in results if r.payload
                        )

                        response = ollama.chat(
                            model=LLM_NAME,
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You answer questions about government schemes. "
                                        "Use only the supplied PDF excerpts. Do not invent "
                                        "rules or facts. If the excerpts do not contain "
                                        "the answer, say so. Cite supporting page numbers "
                                        "using [Page N]."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"PDF excerpts:\n{context}\n\n"
                                        f"Question: {question}\n\n"
                                        "Give a direct, clear answer with page citations."
                                    )
                                }
                            ]
                        )
                        answer = response["message"]["content"]

                st.markdown(answer)

            except Exception as exc:
                answer = (
                    "An error occurred while generating the answer. "
                    "Check that Ollama is running and the model is available.\n\n"
                    f"Details: `{exc}`"
                )
                st.error(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
