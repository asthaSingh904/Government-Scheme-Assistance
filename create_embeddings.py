
import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

INPUT_FILE = Path("Data/Chunks/hybrid_chunks_v1_draft.json")
OUTPUT_DIR = Path("Data/Embeddings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "embeddings_hybrid_v1.npz"
METADATA_FILE = OUTPUT_DIR / "metadata_hybrid_v1.json"

MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 4


def main():
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    print(f"Loaded {len(chunks)} hybrid chunks.")
    print(f"Loading model: {MODEL_NAME}")

    model = TextEmbedding(model_name=MODEL_NAME)
    all_embeddings = []

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            "passage: " + chunk["text"]
            for chunk in batch
        ]

        embeddings = list(model.embed(texts))

        all_embeddings.extend(
            np.asarray(embedding, dtype=np.float32)
            for embedding in embeddings
        )

        print(
            f"Embedded {min(start + len(batch), len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    embedding_matrix = np.stack(all_embeddings)

    if embedding_matrix.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    if embedding_matrix.shape[1] != 1024:
        raise ValueError(
            f"Unexpected embedding dimension: {embedding_matrix.shape[1]}"
        )

    # Preserve all metadata, including hybrid-specific fields.
    metadata = chunks

    np.savez_compressed(
        OUTPUT_FILE,
        embeddings=embedding_matrix
    )

    with METADATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print("\nHybrid embedding generation completed.")
    print("Chunks:", len(chunks))
    print("Embedding shape:", embedding_matrix.shape)
    print("Embeddings saved to:", OUTPUT_FILE)
    print("Metadata saved to:", METADATA_FILE)


if __name__ == "__main__":
    main()
