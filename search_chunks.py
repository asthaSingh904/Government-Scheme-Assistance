import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

EMBEDDINGS_FILE = Path("Data/Embeddings/embeddings.npz")
METADATA_FILE = Path("Data/Embeddings/metadata.json")
MODEL_NAME = "intfloat/multilingual-e5-large"
TOP_K = 5


def main():
    with np.load(EMBEDDINGS_FILE) as data:
        embeddings = data["embeddings"].astype(np.float32)

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    model = TextEmbedding(model_name=MODEL_NAME)

    print("\nGovernment Scheme Assistance — Semantic Search")
    question = input("\nEnter your scholarship question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    query_vector = np.asarray(
        list(model.query_embed("query: " + question))[0],
        dtype=np.float32,
    )

    # Normalize vectors before calculating cosine similarity.
    query_vector /= max(np.linalg.norm(query_vector), 1e-12)
    normalized_embeddings = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True),
        1e-12,
    )

    scores = normalized_embeddings @ query_vector
    top_indices = np.argsort(scores)[::-1][:min(TOP_K, len(metadata))]

    print("\nMost relevant document chunks:\n")

    for rank, index in enumerate(top_indices, start=1):
        item = metadata[int(index)]
        print(f"{rank}. Similarity: {scores[index]:.4f}")
        print(f"   Source: {item['source']}")
        print(f"   Chunk ID: {item['chunk_id']}")
        print(f"   Text: {item['text'][:1000]}...")
        print("-" * 70)


if __name__ == "__main__":
    main()
