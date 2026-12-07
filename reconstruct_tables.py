
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "Data" / "Tables" / "extracted_table_cells.json"
OUTPUT_FILE = BASE_DIR / "Data" / "Tables" / "reconstructed_tables.json"

ROW_TOLERANCE = 2.0


def normalize_text(text):
    """Normalize whitespace without guessing missing or broken words."""
    return " ".join(text.split())


def group_cells_into_rows(cells):
    """Group cells whose top coordinates are approximately aligned."""

    valid_cells = [
        cell for cell in cells
        if cell.get("bbox") is not None and cell.get("text", "").strip()
    ]

    valid_cells.sort(
        key=lambda cell: (
            cell["bbox"][1],
            cell["bbox"][0]
        )
    )

    rows = []

    for cell in valid_cells:
        x0, y0, x1, y1 = cell["bbox"]

        matching_row = None

        for row in rows:
            if abs(y0 - row["anchor_y"]) <= ROW_TOLERANCE:
                matching_row = row
                break

        if matching_row is None:
            matching_row = {
                "anchor_y": y0,
                "cells": []
            }
            rows.append(matching_row)

        matching_row["cells"].append({
            "cell_index": cell["cell_index"],
            "x0": round(x0, 2),
            "y0": round(y0, 2),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "text": normalize_text(cell["text"])
        })

    for row in rows:
        row["cells"].sort(key=lambda cell: cell["x0"])
        row["row_text"] = " | ".join(
            cell["text"] for cell in row["cells"]
        )
        row["y"] = round(row["anchor_y"], 2)
        del row["anchor_y"]

    return rows


def main():
    if not INPUT_FILE.exists():
        print("Input file not found:", INPUT_FILE)
        return

    tables = json.loads(
        INPUT_FILE.read_text(encoding="utf-8")
    )

    reconstructed = []

    for table in tables:
        rows = group_cells_into_rows(table["cells"])

        reconstructed.append({
            "source": table["source"],
            "page": table["page"],
            "table_index": table["table_index"],
            "original_row_count": table["row_count"],
            "original_column_count": table["column_count"],
            "extraction_method": "coordinate_row_reconstruction",
            "rows": rows
        })

    OUTPUT_FILE.write_text(
        json.dumps(reconstructed, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Tables processed:", len(reconstructed))
    print(
        "Reconstructed rows:",
        sum(len(table["rows"]) for table in reconstructed)
    )
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
