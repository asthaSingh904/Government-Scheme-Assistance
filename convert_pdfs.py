
from pathlib import Path
import io
import pymupdf
import pytesseract
from PIL import Image

RAW_DIR = Path("Data/Raw")
OUTPUT_DIR = Path("Data/Processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OCR_THRESHOLD = 30
OCR_DPI = 300
OCR_LANGUAGES = "eng+hin"


def extract_pdf(pdf_path):
    pages_text = []

    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            extraction_method = "TEXT"

            if len(text) < OCR_THRESHOLD:
                pix = page.get_pixmap(dpi=OCR_DPI)
                image = Image.open(io.BytesIO(pix.tobytes("png")))

                text = pytesseract.image_to_string(
                    image,
                    lang=OCR_LANGUAGES
                ).strip()

                extraction_method = "OCR"

            pages_text.append(
                f"[PAGE {page_num} | {extraction_method}]\n{text}"
            )

            print(
                f"  Page {page_num}/{len(doc)}: "
                f"{extraction_method}, {len(text)} characters"
            )

    return "\n\n".join(pages_text)


def main():
    pdf_files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
    )

    print(f"PDFs found: {len(pdf_files)}")

    successful = 0
    failed = 0

    for pdf_path in pdf_files:
        relative_path = pdf_path.relative_to(RAW_DIR).with_suffix(".txt")
        output_path = OUTPUT_DIR / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            print(f"\nProcessing: {pdf_path}")

            text = extract_pdf(pdf_path)
            output_path.write_text(text, encoding="utf-8")

            print(f"Saved: {output_path}")
            successful += 1

        except Exception as error:
            print(f"FAILED: {pdf_path}: {error}")
            failed += 1

    print("\nConversion summary")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
