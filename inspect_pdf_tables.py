import fitz
import json
from pathlib import Path

PDF_DIR = Path("Data/Raw")
OUTPUT_DIR = Path("Evaluation/table_inspection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report = []

for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
    print(f"\nInspecting: {pdf_path.name}")

    doc = fitz.open(pdf_path)
    document_report = {
        "document": pdf_path.name,
        "pages": len(doc),
        "tables_found": 0,
        "table_details": []
    }

    for page_number, page in enumerate(doc, start=1):
        try:
            finder = page.find_tables()
            tables = finder.tables

            for table_index, table in enumerate(tables, start=1):
                extracted = table.extract()

                if not extracted:
                    continue

                document_report["tables_found"] += 1

                detail = {
                    "page": page_number,
                    "table_index": table_index,
                    "rows": len(extracted),
                    "columns": max(
                        (len(row) for row in extracted),
                        default=0
                    ),
                    "data": extracted
                }

                document_report["table_details"].append(detail)

                print(
                    f"  Page {page_number}: "
                    f"Table {table_index}, "
                    f"{len(extracted)} rows"
                )

        except Exception as error:
            print(
                f"  Error on page {page_number}: {error}"
            )

    report.append(document_report)

    doc.close()

output_file = OUTPUT_DIR / "table_inspection.json"

output_file.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

total_tables = sum(
    item["tables_found"] for item in report
)

print("\n========== INSPECTION SUMMARY ==========")
print("PDFs inspected:", len(report))
print("Total tables detected:", total_tables)
print("Report saved:", output_file)
