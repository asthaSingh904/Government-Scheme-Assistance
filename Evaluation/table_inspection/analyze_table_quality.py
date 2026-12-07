
import json
from pathlib import Path

INPUT = Path("Evaluation/table_inspection/table_inspection.json")
OUTPUT = Path("Evaluation/table_inspection/table_quality_report.json")

data = json.loads(INPUT.read_text(encoding="utf-8"))

report = []

for document in data:
    for table in document.get("table_details", []):

        rows = table.get("data", [])

        total_cells = sum(len(row) for row in rows)
        filled_cells = sum(
            1 for row in rows
            for cell in row
            if cell and str(cell).strip()
        )

        total_chars = sum(
            len(str(cell).strip())
            for row in rows
            for cell in row
            if cell
        )

        row_count = table.get("rows", 0)
        col_count = table.get("columns", 0)

        fill_ratio = (
            filled_cells / total_cells
            if total_cells else 0
        )

        avg_cell_length = (
            total_chars / filled_cells
            if filled_cells else 0
        )

        if row_count < 2 or col_count < 2:
            status = "REVIEW"
        elif fill_ratio < 0.20:
            status = "REVIEW"
        elif avg_cell_length > 150:
            status = "REVIEW"
        else:
            status = "CANDIDATE"

        report.append({
            "document": document["document"],
            "page": table["page"],
            "table_index": table["table_index"],
            "rows": row_count,
            "columns": col_count,
            "fill_ratio": round(fill_ratio, 3),
            "avg_cell_length": round(avg_cell_length, 2),
            "status": status
        })

OUTPUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

candidate_count = sum(
    item["status"] == "CANDIDATE"
    for item in report
)

review_count = len(report) - candidate_count

print("Total detected tables:", len(report))
print("Candidate tables:", candidate_count)
print("Tables requiring review:", review_count)
print("Saved:", OUTPUT)
