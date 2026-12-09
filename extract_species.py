import csv
import json
import re
from pathlib import Path

import fitz

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "annas-arch-904849f75b44.pdf"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
JSON_PATH = DATA_DIR / "species.json"
CSV_PATH = DATA_DIR / "species.csv"


def clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def parse_family(text: str):
    if "–" in text:
        parts = [p.strip() for p in text.split("–") if p.strip()]
        if len(parts) >= 2:
            return parts[-1]
    return ""


def is_species_heading(line: str) -> bool:
    if not line:
        return False
    if line.upper() == line and len(line) > 2 and "FLATWORM" in line.upper():
        return True
    if line == "UNDESCRIBED":
        return True
    if re.fullmatch(r"[A-Za-z0-9'’\- /&]+", line) and len(line) < 80:
        if line.isupper() and "SIZE" not in line.upper() and "ID" not in line.upper():
            return True
    return False


def extract_entries_from_text(page_num: int, text: str):
    lines = [clean_line(line) for line in text.splitlines() if clean_line(line)]
    lines = [line for line in lines if not re.fullmatch(r"\d+", line)]

    section = ""
    for line in lines:
        if re.search(r"flatworm|flatworms|platyhelminthes|platyhelminthes", line.lower()):
            section = line
            break

    entries = []
    current = None
    description_started = False

    def finalize_entry():
        nonlocal current, description_started
        if not current:
            return
        # keep only text that is useful
        description = " ".join(current.get("description_lines", [])).strip()
        current["description"] = description
        current["raw_text"] = "\n".join(current.get("raw_text_lines", [])).strip()
        entries.append(current)
        current = None
        description_started = False

    for line in lines:
        if is_species_heading(line) and current is None:
            current = {
                "page": page_num,
                "section": section,
                "common_name": None,
                "scientific_name": "",
                "family": "",
                "size": "",
                "description": "",
                "description_lines": [],
                "raw_text_lines": [line],
            }
            if line != "UNDESCRIBED":
                current["common_name"] = line
            description_started = False
            continue

        if is_species_heading(line) and current is not None:
            # finalize previous entry and start a new one
            finalize_entry()
            current = {
                "page": page_num,
                "section": section,
                "common_name": None,
                "scientific_name": "",
                "family": "",
                "size": "",
                "description": "",
                "description_lines": [],
                "raw_text_lines": [line],
            }
            if line != "UNDESCRIBED":
                current["common_name"] = line
            description_started = False
            continue

        if current is None:
            continue

        current["raw_text_lines"].append(line)

        if not current.get("scientific_name") and line != "UNDESCRIBED":
            if re.search(r"[A-Z][a-z]+\s+", line) or line.startswith("cf.") or line.startswith("sp.") or line.startswith("sp"):
                current["scientific_name"] = line
                continue

        if not current.get("family") and "–" in line:
            current["family"] = parse_family(line)
            continue

        if line.upper().startswith("SIZE:"):
            current["size"] = line.split(":", 1)[1].strip()
            continue

        if line.upper().startswith("ID:"):
            description_started = True
            current["description_lines"].append(line.split(":", 1)[1].strip())
            continue

        if description_started:
            current["description_lines"].append(line)

    finalize_entry()
    return entries


def main():
    doc = fitz.open(PDF_PATH)
    all_entries = []
    for idx in range(36, len(doc)):
        page = doc[idx]
        text = page.get_text()
        entries = extract_entries_from_text(idx + 1, text)
        all_entries.extend(entries)

    # keep only entries that have some scientific name or description
    all_entries = [e for e in all_entries if e.get("scientific_name") or e.get("description")]

    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)

    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["page", "section", "common_name", "scientific_name", "family", "size", "description"])
        writer.writeheader()
        for entry in all_entries:
            writer.writerow({
                "page": entry.get("page", ""),
                "section": entry.get("section", ""),
                "common_name": entry.get("common_name", ""),
                "scientific_name": entry.get("scientific_name", ""),
                "family": entry.get("family", ""),
                "size": entry.get("size", ""),
                "description": entry.get("description", ""),
            })

    print(f"Processed {len(doc)} pages, extracted {len(all_entries)} entries")
    print(f"Saved to {JSON_PATH} and {CSV_PATH}")


if __name__ == "__main__":
    main()
