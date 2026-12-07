
import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

BASE_DIR = Path(__file__).resolve().parent

EMBEDDINGS_FILE = (
    BASE_DIR / "Data/Embeddings/embeddings_hybrid_v2.npz"
)

METADATA_FILE = (
    BASE_DIR / "Data/Embeddings/metadata_hybrid_v2.json"
)

DB_DIR = BASE_DIR / "Data/Qdrant"

COLLECTION_NAME = "government_schemes_hybrid_v2"

VECTOR_SIZE = 1024
BATCH_SIZE = 16


def main():
    if not EMBEDDINGS_FILE.exists() or not METADATA_FILE.exists():
        raise FileNotFoundError(
            "Hybrid embedding or metadata files are missing."
        )

    with np.load(EMBEDDINGS_FILE) as data:
        embeddings = data["embeddings"].astype(np.float32)

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if embeddings.shape != (len(metadata), VECTOR_SIZE):
        raise ValueError(
            f"Unexpected shapes: embeddings={embeddings.shape}, "
            f"metadata={len(metadata)}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numeric values.")

    chunk_ids = [item["chunk_id"] for item in metadata]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found in metadata.")

    DB_DIR.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(DB_DIR))

    try:
        if client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                f"Collection {COLLECTION_NAME} already exists. "
                "Inspect it before deciding whether to replace it."
            )

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

        for start in range(0, len(metadata), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(metadata))

            points = [
                models.PointStruct(
                    id=index,
                    vector=embeddings[index].tolist(),
                    payload=metadata[index],
                )
                for index in range(start, end)
            ]

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True,
            )

            print(f"Imported {end}/{len(metadata)} chunks")

        info = client.get_collection(COLLECTION_NAME)

        print("\nHybrid Qdrant setup completed.")
        print("Collection:", COLLECTION_NAME)
        print("Stored vectors:", info.points_count)
        print("Vector dimensions:", VECTOR_SIZE)
        print("Database directory:", DB_DIR)

        if info.points_count != len(metadata):
            raise RuntimeError(
                "Stored vector count does not match metadata count."
            )

    finally:
        client.close()


if __name__ == "__main__":
    main()
