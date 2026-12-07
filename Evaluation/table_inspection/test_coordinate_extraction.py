
import pymupdf
import re

# Configuration
PDF_PATH = "Data/Raw/DEPDGuidelines.pdf"
PAGE_NUMBER = 35

# Column boundaries (based on the inspected PDF page)
COLUMNS = {
    "institute": (115, 285),
    "location": (285, 475),
    "state": (475, 560),
}


def extract_spans(page):
    """Extract text spans with their coordinates."""
    spans = []

    data = page.get_text("dict")

    for block in data["blocks"]:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span["text"].strip()

                if text:
                    x0, y0, x1, y1 = span["bbox"]

                    spans.append({
                        "x": x0,
                        "y": y0,
                        "text": text
                    })

    return spans


def find_serial_numbers(spans):
    """Find serial numbers that identify table records."""
    serials = [
        span for span in spans
        if span["x"] < 115
        and re.fullmatch(r"\d+\.", span["text"])
    ]

    return sorted(serials, key=lambda item: item["y"])


def extract_records(spans, serials, page_height):
    """Reconstruct table records using vertical boundaries."""
    records = []

    for i, serial in enumerate(serials):

        previous_y = (
            serials[i - 1]["y"]
            if i > 0
            else 0
        )

        next_y = (
            serials[i + 1]["y"]
            if i + 1 < len(serials)
            else page_height
        )

        start_y = (previous_y + serial["y"]) / 2
        end_y = (serial["y"] + next_y) / 2

        record = {
            "serial": serial["text"],
            "institute": [],
            "location": [],
            "state": []
        }

        for span in spans:

            if not (start_y <= span["y"] < end_y):
                continue

            for column, (left, right) in COLUMNS.items():

                if left <= span["x"] < right:
                    record[column].append(span)
                    break

        # Sort each column by vertical position
        for column in COLUMNS:
            record[column].sort(key=lambda item: item["y"])

        records.append(record)

    return records


def print_records(records):
    """Print reconstructed table records."""
    for record in records:
        print("\n" + "=" * 65)
        print("Serial:", record["serial"])

        for column in COLUMNS:
            value = " ".join(
                item["text"] for item in record[column]
            )

            print(f"{column}: {value}")


def main():
    doc = pymupdf.open(PDF_PATH)

    if PAGE_NUMBER < 1 or PAGE_NUMBER > len(doc):
        raise ValueError("Invalid page number")

    page = doc[PAGE_NUMBER - 1]

    print("Document:", PDF_PATH)
    print("Page:", PAGE_NUMBER)

    spans = extract_spans(page)
    serials = find_serial_numbers(spans)

    if not serials:
        print("No serial numbers detected.")
        doc.close()
        return

    records = extract_records(
        spans,
        serials,
        page.rect.height
    )

    print_records(records)

    doc.close()


if __name__ == "__main__":
    main()

