
from pathlib import Path
import json
import re

INPUT_DIR = Path("Data/Cleaned")
OUTPUT_DIR = Path("Data/Chunks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 350
CHUNK_OVERLAP = 60

PAGE_PATTERN = re.compile(
    r"(?m)^\[PAGE (\d+) \| (TEXT|OCR)\]\s*$"
)


def split_into_chunks(text, page_num, extraction_method):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))

        chunk_text = " ".join(words[start:end]).strip()

        if chunk_text:
            chunks.append({
                "page": page_num,
                "extraction_method": extraction_method,
                "start_word": start,
                "end_word": end,
                "text": chunk_text
            })

        if end == len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def process_document(path):
    text = path.read_text(encoding="utf-8")
    matches = list(PAGE_PATTERN.finditer(text))

    document_chunks = []

    for i, match in enumerate(matches):
        page_num = int(match.group(1))
        extraction_method = match.group(2)

        content_start = match.end()
        content_end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        page_text = text[content_start:content_end].strip()

        if not page_text:
            continue

        chunks = split_into_chunks(
            page_text,
            page_num,
            extraction_method
        )

        document_chunks.extend(chunks)

    return document_chunks


def main():
    files = sorted(INPUT_DIR.rglob("*.txt"))
    all_chunks = []

    for path in files:
        chunks = process_document(path)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{path.stem}_{index:04d}",
                "source": path.name,
                "chunk_index": index,
                **chunk
            })

        print(f"{path.name!r}: {len(chunks)} chunks")

    output_path = OUTPUT_DIR / "chunks_page_aware.json"

    output_path.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\nDocuments processed: {len(files)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
