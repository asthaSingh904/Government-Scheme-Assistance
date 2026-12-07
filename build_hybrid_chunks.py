import json
import re
from pathlib import Path


# ==================================================
# PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

TEXT_CHUNKS_FILE = (
    BASE_DIR / "Data" / "Chunks" / "chunks_page_aware.json"
)

RECONSTRUCTED_TABLES_FILE = (
    BASE_DIR / "Data" / "Tables" / "reconstructed_tables.json"
)

VALIDATION_FILE = (
    BASE_DIR / "Data" / "Tables" / "table_validation_report.json"
)

OVERRIDES_FILE = (
    BASE_DIR / "Data" / "Tables" / "table_review_overrides.json"
)

OUTPUT_FILE = (
    BASE_DIR / "Data" / "Chunks" / "hybrid_chunks_v1_draft.json"
)

ROWS_PER_TABLE_CHUNK = 5


# ==================================================
# JSON LOADING
# ==================================================

def load_json(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"Required file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_list(data, filename):
    if not isinstance(data, list):
        raise ValueError(f"{filename} must contain a JSON list.")
    return data


# ==================================================
# NORMALIZATION AND MATCHING
# ==================================================

def normalize_source(source):
    """
    Normalize source filenames for matching.
    Example: ANNEXURE.pdf and ANNEXURE.txt become the same source.
    """
    source = Path(str(source)).name
    source = re.sub(
        r"\.(pdf|txt)$",
        "",
        source,
        flags=re.IGNORECASE
    )
    return source.strip().lower()


def make_table_key(record):
    return (
        normalize_source(record.get("source", "")),
        int(record.get("page", -1)),
        int(record.get("table_index", -1))
    )


# ==================================================
# TARGETED OCR/TEXT CORRECTIONS
# ==================================================

def apply_targeted_corrections(text, source, page=None):
    """
    Correct only the confirmed split state names in the two DEPD documents.
    These replacements are intentionally narrow and are not general
    line-joining rules.
    """
    depd_sources = {
        "DEPDGuidelines.txt",
        "DEPDGuidelines_1.txt"
    }

    if Path(str(source)).name not in depd_sources:
        return text