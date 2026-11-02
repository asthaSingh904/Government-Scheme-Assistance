
from pathlib import Path
import io
import pymupdf
import pytesseract
from PIL import Image

RAW_DIR = Path("Data/Raw")
OUTPUT_DIR = Path("Data/Processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path):
    pages_text = []

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            text = page.get_text("text").strip()

            if len(text) < 30:
                pix = page.get_pixmap(dpi=300)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(
                    image, lang="eng+hin"
                ).strip()

            pages_text.append(text)

    return "\n\n".join(pages_text)


def main():
    pdf_files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
    )

    print(f"PDFs found: {len(pdf_files)}")

    for pdf_path in pdf_files:
        # Preserve subdirectory structure and original filename.
        relative_path = pdf_path.relative_to(RAW_DIR).with_suffix(".txt")
        output_path = OUTPUT_DIR / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            print(f"Processing: {pdf_path}")
            text = extract_pdf(pdf_path)
            output_path.write_text(text, encoding="utf-8")
            print(f"Saved: {output_path}")
        except Exception as error:
            print(f"FAILED: {pdf_path}: {error}")

    print("Conversion finished.")


if __name__ == "__main__":
    main()

