from pathlib import Path
import json
import re

INPUT_DIR = Path("Data/Cleaned")
OUTPUT_DIR = Path("Data/Chunks")
OUTPUT_FILE = OUTPUT_DIR / "chunks_by_section_v2.json"

MAX_WORDS = 350
OVERLAP_WORDS = 60

# Detect major numbered headings, not numbered subsections.
HEADING_PATTERN = re.compile(
    r"(?m)^[ \t]*(\d{1,2})\.[ \t]+"
    r"([A-Z][^\n]{2,120})[ \t]*$"
)


def split_into_sections(text):
    matches = list(HEADING_PATTERN.finditer(text))
    sections = []

    if not matches:
        return [("General", text)]

    if matches[0].start() > 0:
        sections.append(("Introduction", text[:matches[0].start()]))

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        heading = match.group(0).strip()
        content = text[start:end].strip()

        if content:
            sections.append((heading, content))

    return sections


def split_words(text):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + MAX_WORDS, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - OVERLAP_WORDS

    return chunks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    files = sorted(INPUT_DIR.glob("*.txt"))

    for path in files:
        text = path.read_text(encoding="utf-8")
        sections = split_into_sections(text)
        count = 0

        for section_index, (heading, section_text) in enumerate(sections):
            pieces = split_words(section_text)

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
                    "text": piece
                })
                count += 1

        print(f"{path.name!r}: {count} chunks")

    OUTPUT_FILE.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nDocuments processed:", len(files))
    print("Total chunks:", len(all_chunks))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
