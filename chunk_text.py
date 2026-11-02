
from pathlib import Path
import json
import re

INPUT_DIR = Path("Data/Cleaned")
OUTPUT_DIR = Path("Data/Chunks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_into_chunks(text):
    # Split on whitespace while preserving readable text.
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunk_text = " ".join(words[start:end]).strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "start_word": start,
                "end_word": end
            })

        if end == len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def main():
    files = sorted(INPUT_DIR.glob("*.txt"))
    all_chunks = []

    for path in files:
        text = path.read_text(encoding="utf-8")
        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{path.stem}_{index:04d}",
                "source": path.name,
                "chunk_index": index,
                "start_word": chunk["start_word"],
                "end_word": chunk["end_word"],
                "text": chunk["text"]
            })

        print(f"{path.name!r}: {len(chunks)} chunks")

    output_path = OUTPUT_DIR / "chunks.json"
    output_path.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\nDocuments processed: {len(files)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
