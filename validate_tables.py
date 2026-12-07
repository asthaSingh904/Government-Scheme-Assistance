
from pathlib import Path
import json
import re

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "Data" / "Tables" / "extracted_table_cells.json"
OUTPUT_FILE = BASE_DIR / "Data" / "Tables" / "table_validation_report.json"


def analyze_table(table):
    cells = table["cells"]

    nonempty = [
        cell["text"].strip()
        for cell in cells
        if cell["text"].strip()
    ]

    nonempty_count = len(nonempty)
    total_cells = len(cells)

    row_count = table["row_count"]
    column_count = table["column_count"]

    long_cells = sum(len(text) > 100 for text in nonempty)

    sentence_cells = sum(
        bool(re.search(r"[.!?]\s+[A-Z]", text))
        for text in nonempty
    )

    numeric_cells = sum(
        bool(re.fullmatch(r"[\d,./%()\- ]+", text))
        for text in nonempty
    )

    reasons = []

    if nonempty_count <= 2:
        category = "sparse_or_form"
        reasons.append("Very few non-empty cells")

    elif (
        long_cells >= 2
        and long_cells / nonempty_count >= 0.5
        and sentence_cells >= 1
    ):
        category = "prose_like"
        reasons.append("Many long text cells with sentence-like content")

    elif (
        nonempty_count >= 4
        and row_count >= 2
        and column_count >= 2
    ):
        category = "structured_candidate"
        reasons.append("Multiple non-empty cells across a multi-row layout")

    else:
        category = "manual_review"
        reasons.append("Insufficient evidence for automatic classification")

    return {
        "source": table["source"],
        "page": table["page"],
        "table_index": table["table_index"],
        "detected_rows": row_count,
        "detected_columns": column_count,
        "total_cells": total_cells,
        "nonempty_cells": nonempty_count,
        "long_cells": long_cells,
        "sentence_like_cells": sentence_cells,
        "numeric_cells": numeric_cells,
        "category": category,
        "reasons": reasons
    }


def main():
    tables = json.loads(
        INPUT_FILE.read_text(encoding="utf-8")
    )

    report = [analyze_table(table) for table in tables]

    OUTPUT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Tables analyzed:", len(report))
    print("\nClassification summary:")

    categories = [
        "structured_candidate",
        "prose_like",
        "sparse_or_form",
        "manual_review"
    ]

    for category in categories:
        count = sum(item["category"] == category for item in report)
        print(f"{category}: {count}")

    print("\nSaved report:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
