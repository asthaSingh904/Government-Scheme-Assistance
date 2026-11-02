import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

BASE_DIR = Path(__file__).resolve().parent

EMBEDDINGS_FILE = BASE_DIR / "Data/Embeddings/embeddings.npz"
METADATA_FILE = BASE_DIR / "Data/Embeddings/metadata.json"
DB_DIR = BASE_DIR / "Data/Qdrant"
COLLECTION_NAME = "government_schemes"

VECTOR_SIZE = 1024
BATCH_SIZE = 32


def main():
    if not EMBEDDINGS_FILE.exists() or not METADATA_FILE.exists():
        raise FileNotFoundError(
            "Embedding files are missing. Check Data/Embeddings/."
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

    DB_DIR.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(DB_DIR))

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        print("Removed the previous collection.")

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
    print("\nQdrant setup completed.")
    print("Collection:", COLLECTION_NAME)
    print("Stored vectors:", info.points_count)
    print("Vector dimensions:", VECTOR_SIZE)
    print("Database directory:", DB_DIR)

    client.close()


if __name__ == "__main__":
    main()
