
import json
import re
from pathlib import Path

INPUT = Path("Evaluation/table_inspection/table_inspection.json")
OUTPUT = Path("Evaluation/table_inspection/table_quality_report_v2.json")

data = json.loads(INPUT.read_text(encoding="utf-8"))

report = []

for document in data:
    for table in document.get("table_details", []):

        rows = table.get("data", [])
        row_count = table.get("rows", 0)
        col_count = table.get("columns", 0)

        cells = [
            str(cell).strip()
            for row in rows
            for cell in row
            if cell and str(cell).strip()
        ]

        total_cells = row_count * col_count
        filled_cells = len(cells)

        fill_ratio = (
            filled_cells / total_cells
            if total_cells else 0
        )

        combined_text = " ".join(cells)

        paragraph_indicators = [
            "the amount of",
            "as and when",
            "would be",
            "in case of",
            "subject to",
            "students who",
            "the candidates",
            "for the purpose",
        ]

        paragraph_score = sum(
            phrase in combined_text.lower()
            for phrase in paragraph_indicators
        )

        numeric_cells = sum(
            bool(re.search(r"\d", cell))
            for cell in cells
        )

        numeric_ratio = (
            numeric_cells / filled_cells
            if filled_cells else 0
        )

        avg_cell_length = (
            sum(map(len, cells)) / len(cells)
            if cells else 0
        )

        if row_count == 1:
            status = "REVIEW_REQUIRED"

        elif paragraph_score >= 2 and avg_cell_length > 80:
            status = "LIKELY_TEXT"

        elif col_count >= 8 and fill_ratio < 0.30:
            status = "COMPLEX_TABLE"

        elif avg_cell_length > 180:
            status = "REVIEW_REQUIRED"

        elif fill_ratio >= 0.30:
            status = "NATIVE_TABLE_CANDIDATE"

        else:
            status = "REVIEW_REQUIRED"

        report.append({
            "document": document["document"],
            "page": table["page"],
            "table_index": table["table_index"],
            "rows": row_count,
            "columns": col_count,
            "fill_ratio": round(fill_ratio, 3),
            "avg_cell_length": round(avg_cell_length, 2),
            "numeric_ratio": round(numeric_ratio, 3),
            "paragraph_score": paragraph_score,
            "status": status,
        })

OUTPUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

from collections import Counter

counts = Counter(item["status"] for item in report)

print("Total tables:", len(report))

for status, count in counts.items():
    print(f"{status}: {count}")

print("Saved:", OUTPUT)
