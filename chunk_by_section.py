from pathlib import Path
import json
import re

INPUT_DIR = Path("Data/Cleaned")
OUTPUT_DIR = Path("Data/Chunks")
OUTPUT_FILE = OUTPUT_DIR / "chunks_by_section.json"

MAX_WORDS = 350
OVERLAP_WORDS = 60

HEADING_PATTERN = re.compile(
    r"(?m)^\s*(\d+(?:\.\d+)*\.?)\s+([A-Z][^\n]*)$"
)


def split_into_sections(text):
    matches = list(HEADING_PATTERN.finditer(text))
    sections = []

    if not matches:
        return [("General", text)]

    if matches[0].start() > 0:
        sections.append(("Introduction", text[:matches[0].start()]))

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        heading = match.group(0).strip()
        section_text = text[start:end].strip()

        if section_text:
            sections.append((heading, section_text))

    return sections


def split_words(text, max_words, overlap_words):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap_words

    return chunks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []

    files = sorted(INPUT_DIR.glob("*.txt"))

    for path in files:
        text = path.read_text(encoding="utf-8")
        sections = split_into_sections(text)
        document_count = 0

        for section_index, (heading, section_text) in enumerate(sections):
            pieces = split_words(
                section_text,
                MAX_WORDS,
                OVERLAP_WORDS,
            )

            for piece_index, piece in enumerate(pieces):
                all_chunks.append({
                    "chunk_id": (
                        f"{path.stem}_S{section_index:03d}_"
                        f"{piece_index:03d}"
                    ),
                    "source": path.name,
                    "section": heading,
                    "section_index": section_index,
                    "chunk_index": piece_index,
                    "text": piece,
                })
                document_count += 1

        print(f"{path.name!r}: {document_count} chunks")

    OUTPUT_FILE.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nDocuments processed:", len(files))
    print("Total chunks:", len(all_chunks))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
