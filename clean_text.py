
from pathlib import Path
import re

INPUT_DIR = Path("Data/Processed")
OUTPUT_DIR = Path("Data/Cleaned")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    # Normalize Windows and old-style line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove trailing spaces from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Reduce excessive blank lines to a maximum of two
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Normalize repeated horizontal spaces and tabs
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Preserve paragraph boundaries and meaningful punctuation
    return text.strip()


def main():
    files = sorted(INPUT_DIR.glob("*.txt"))

    if not files:
        print(f"No TXT files found in {INPUT_DIR}")
        return

    print(f"Text files found: {len(files)}")

    for path in files:
        try:
            original = path.read_text(encoding="utf-8")
            cleaned = clean_text(original)

            output_path = OUTPUT_DIR / path.name
            output_path.write_text(cleaned, encoding="utf-8")

            print(f"Cleaned: {path.name}")
        except Exception as error:
            print(f"FAILED: {path.name}: {error}")

    print("Text cleaning finished.")


if __name__ == "__main__":
    main()
