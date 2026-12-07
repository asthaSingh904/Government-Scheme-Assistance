
from pathlib import Path
import json
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "Data" / "Raw"
OUTPUT_DIR = BASE_DIR / "Data" / "Tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "extracted_table_cells.json"


def extract_cell_text(words, bbox):
    x0, y0, x1, y1 = bbox

    cell_words = [
        word for word in words
        if x0 <= (word[0] + word[2]) / 2 < x1
        and y0 <= (word[1] + word[3]) / 2 < y1
    ]

    cell_words.sort(
        key=lambda word: (round(word[1], 1), word[0])
    )

    lines = {}

    for word in cell_words:
        line_y = round(word[1], 1)
        lines.setdefault(line_y, [])
        lines[line_y].append(word)

    text_lines = []

    for line_y in sorted(lines):
        line_words = sorted(lines[line_y], key=lambda w: w[0])
        text_lines.append(" ".join(w[4] for w in line_words))

    return "\n".join(text_lines)


def extract_pdf_tables(pdf_path):
    extracted_tables = []

    source = pdf_path.relative_to(RAW_DIR).with_suffix(".txt").as_posix()

    with pymupdf.open(pdf_path) as doc:

        for page_number, page in enumerate(doc, start=1):

            try:
                finder = page.find_tables()
                words = page.get_text("words")

                for table_index, table in enumerate(
                    finder.tables, start=1
                ):

                    cells = []

                    for cell_index, bbox in enumerate(
                        table.cells, start=1
                    ):

                        if bbox is None:
                            continue

                        text = extract_cell_text(words, bbox)

                        cells.append({
                            "cell_index": cell_index,
                            "bbox": list(bbox),
                            "text": text
                        })

                    extracted_tables.append({
                        "source": source,
                        "page": page_number,
                        "table_index": table_index,
                        "row_count": table.row_count,
                        "column_count": table.col_count,
                        "table_bbox": list(table.bbox),
                        "extraction_method": "coordinate_cell_extraction",
                        "cells": cells
                    })

            except Exception as error:
                print(
                    f"Failed: {pdf_path.name}, "
                    f"page {page_number}: {error}"
                )

    return extracted_tables


def main():
    pdf_files = sorted(RAW_DIR.rglob("*.pdf"))

    all_tables = []

    print("PDFs found:", len(pdf_files))

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        tables = extract_pdf_tables(pdf_path)
        all_tables.extend(tables)

        print("Tables extracted:", len(tables))

    OUTPUT_FILE.write_text(
        json.dumps(all_tables, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("CELL EXTRACTION COMPLETED")
    print("=" * 50)
    print("Total tables:", len(all_tables))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
