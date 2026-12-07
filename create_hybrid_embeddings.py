import json
import time
import numpy as np

from pathlib import Path
from fastembed import TextEmbedding


# File paths
INPUT_FILE = Path("Data/Chunks/hybrid_chunks_v1_draft.json")
OUTPUT_DIR = Path("Data/Embeddings")

CHECKPOINT_FILE = OUTPUT_DIR / "hybrid_v1_checkpoint.npz"
OUTPUT_FILE = OUTPUT_DIR / "embeddings_hybrid_v1.npz"
METADATA_FILE = OUTPUT_DIR / "metadata_hybrid_v1.json"

# Model settings
MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 2
CHECKPOINT_INTERVAL = 20
PAUSE_SECONDS = 2


def save_checkpoint(embeddings, completed, chunk_ids):
    """Save progress safely so the process can resume."""

    temp_file = CHECKPOINT_FILE.with_name(
        CHECKPOINT_FILE.stem + ".tmp.npz"
    )

    matrix = np.stack(embeddings).astype(np.float32)

    np.savez_compressed(
        temp_file,
        embeddings=matrix,
        completed=np.array(completed),
        chunk_ids=np.array(chunk_ids, dtype=str)
    )

    temp_file.replace(CHECKPOINT_FILE)

    print(f"Checkpoint saved: {completed} chunks")


def load_checkpoint(chunk_ids):
    """Load previous progress if a valid checkpoint exists."""

    if not CHECKPOINT_FILE.exists():
        return [], 0

    print("Existing checkpoint found. Checking it...")

    with np.load(CHECKPOINT_FILE, allow_pickle=False) as data:
        saved_ids = data["chunk_ids"].tolist()
        embeddings = data["embeddings"]
        completed = int(data["completed"])

    if saved_ids != chunk_ids:
        raise ValueError(
            "Checkpoint chunk IDs do not match the current input. "
            "Do not delete or overwrite it without checking."
        )

    if completed != len(embeddings):
        raise ValueError("Checkpoint count does not match embeddings.")

    if completed > len(chunk_ids):
        raise ValueError("Checkpoint contains too many embeddings.")

    print(f"Resuming from chunk {completed}/{len(chunk_ids)}")

    return [
        np.asarray(vector, dtype=np.float32)
        for vector in embeddings
    ], completed


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    embeddings, completed = load_checkpoint(chunk_ids)

    if completed == len(chunks):
        print("All chunks are already embedded.")
    else:
        print(f"Total chunks: {len(chunks)}")
        print(f"Already completed: {completed}")
        print(f"Remaining: {len(chunks) - completed}")

        print(f"Loading model: {MODEL_NAME}")
        model = TextEmbedding(model_name=MODEL_NAME)

        for start in range(completed, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]

            texts = [
                "passage: " + chunk["text"]
                for chunk in batch
            ]

            batch_embeddings = list(model.embed(texts))

            if len(batch_embeddings) != len(batch):
                raise ValueError("Embedding count mismatch.")

            for vector in batch_embeddings:
                vector = np.asarray(vector, dtype=np.float32)

                if vector.shape != (1024,):
                    raise ValueError(
                        f"Unexpected embedding shape: {vector.shape}"
                    )

                embeddings.append(vector)

            completed = len(embeddings)

            print(f"Embedded {completed}/{len(chunks)} chunks")

            if (
                completed % CHECKPOINT_INTERVAL == 0
                or completed == len(chunks)
            ):
                save_checkpoint(
                    embeddings,
                    completed,
                    chunk_ids
                )

            # Short pause between batches
            time.sleep(PAUSE_SECONDS)

    # Final validation
    embedding_matrix = np.stack(embeddings)

    if embedding_matrix.shape != (len(chunks), 1024):
        raise ValueError(
            f"Unexpected final embedding shape: "
            f"{embedding_matrix.shape}"
        )

    metadata = chunks

    # Save final embeddings
    np.savez_compressed(
        OUTPUT_FILE,
        embeddings=embedding_matrix
    )

    # Save complete metadata
    with METADATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nHybrid embedding generation completed.")
    print("Total chunks:", len(chunks))
    print("Embedding shape:", embedding_matrix.shape)
    print("Embeddings:", OUTPUT_FILE)
    print("Metadata:", METADATA_FILE)
    print("Checkpoint:", CHECKPOINT_FILE)


if __name__ == "__main__":
    main()
