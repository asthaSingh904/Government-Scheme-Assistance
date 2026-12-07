
from pathlib import Path
import json
import pymupdf

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "Data" / "Raw"
OUTPUT_DIR = BASE_DIR / "Data" / "Tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "extracted_tables.json"


# --------------------------------------------------
# TABLE EXTRACTION
# --------------------------------------------------

def extract_tables_from_pdf(pdf_path):

    extracted_tables = []

    with pymupdf.open(pdf_path) as doc:

        for page_number, page in enumerate(doc, start=1):

            try:
                finder = page.find_tables()

                for table_index, table in enumerate(
                    finder.tables,
                    start=1
                ):

                    rows = table.extract()

                    if not rows:
                        continue

                    extracted_tables.append({
                        "source": pdf_path.relative_to(
                            RAW_DIR
                        ).with_suffix(".txt").as_posix(),

                        "page": page_number,

                        "table_index": table_index,

                        "rows": table.row_count,

                        "columns": table.col_count,

                        "extraction_method": "pymupdf_native",

                        "data": rows,

                    })

            except Exception as error:

                print(
                    f"Table extraction failed: "
                    f"{pdf_path.name}, page {page_number}: {error}"
                )

    return extracted_tables


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    pdf_files = sorted(
        path for path in RAW_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    )

    print("PDFs found:", len(pdf_files))

    all_tables = []

    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        tables = extract_tables_from_pdf(pdf_path)

        all_tables.extend(tables)

        print("Tables extracted:", len(tables))

    OUTPUT_FILE.write_text(
        json.dumps(
            all_tables,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("TABLE EXTRACTION COMPLETED")
    print("=" * 50)

    print("Documents processed:", len(pdf_files))
    print("Total tables extracted:", len(all_tables))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
