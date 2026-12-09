"""Extract species records and matched photos from Reef Creature Identification PDF."""

import json
import re
from pathlib import Path
from typing import Any

import fitz
from PIL import Image
import io

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "annas-arch-904849f75b44.pdf"
OUT_DIR = BASE_DIR / "data"
IMG_DIR = OUT_DIR / "images" / "reef_creatures"
IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "reef_creatures.json"

KNOWN_LOCATIONS = [
    "Indonesia", "Philippines", "Papua New Guinea", "Malaysia", "Thailand",
    "Australia", "Great Barrier Reef", "Palau", "Micronesia", "Fiji",
    "Solomon Islands", "Vanuatu", "Japan", "Okinawa", "Taiwan",
    "Hawaii", "Tahiti", "French Polynesia", "Red Sea", "Indian Ocean",
    "West Pacific", "Indo-Pacific", "Central Pacific", "South Pacific",
    "Coral Sea", "Andaman Sea", "Maldives", "Sri Lanka", "East Africa",
    "Vietnam", "Borneo", "Sulawesi", "Bali", "Komodo", "Raja Ampat",
    "Lembeh", "Milne Bay", "Guam", "Marshall Islands", "Tonga", "Samoa",
]

HABITAT_KEYWORDS = [
    "coral", "stony coral", "soft coral", "gorgonian", "sea fan", "sponge",
    "ascidian", "tunicate", "hydroid", "anemone", "sand", "rubble", "mud",
    "reef", "wall", "ledge", "crevice", "under rocks", "algae", "seagrass",
    "crinoid", "starfish", "sea cucumber", "night", "shallow", "tidepool",
]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_section_map(doc: fitz.Document) -> dict[int, str]:
    """Map 1-based page numbers to the nearest TOC section title."""
    toc = doc.get_toc()
    sections = []
    for _, title, page in toc:
        if 13 <= page <= 498:
            sections.append((page, title.strip()))
    sections.sort()
    page_map: dict[int, str] = {}
    cur_title = "Marine Invertebrates"
    sec_idx = 0
    for p in range(1, len(doc) + 1):
        while sec_idx < len(sections) and sections[sec_idx][0] <= p:
            cur_title = sections[sec_idx][1]
            sec_idx += 1
        page_map[p] = cur_title
    return page_map


def parse_locations(text: str) -> list[str]:
    found = []
    low = text.lower()
    for loc in KNOWN_LOCATIONS:
        if loc.lower() in low:
            found.append(loc)
    return found


def parse_depth_range(text: str) -> tuple[float | None, float | None]:
    """Extract depth in meters from text if mentioned (meters or feet)."""
    # e.g., "10-30 m", "to 40 m", "15–100 ft", "to 60 ft"
    m_range = re.search(r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)\s*m\b", text, re.I)
    if m_range:
        return float(m_range.group(1)), float(m_range.group(2))
    m_single = re.search(r"(?:to|at|below|above|depth[s]?\s*(?:of|to)?)\s*(\d+(?:\.\d+)?)\s*m\b", text, re.I)
    if m_single:
        return 0.0, float(m_single.group(1))
    ft_range = re.search(r"(\d+)\s*[-–to]+\s*(\d+)\s*ft\b", text, re.I)
    if ft_range:
        return round(float(ft_range.group(1)) * 0.3048, 1), round(float(ft_range.group(2)) * 0.3048, 1)
    ft_single = re.search(r"(?:to|at)\s*(\d+)\s*ft\b", text, re.I)
    if ft_single:
        return 0.0, round(float(ft_single.group(1)) * 0.3048, 1)
    if "shallow" in text.lower():
        return 0.0, 15.0
    if "deep" in text.lower():
        return 20.0, 60.0
    return None, None


def parse_habitats(text: str) -> list[str]:
    low = text.lower()
    return [kw for kw in HABITAT_KEYWORDS if kw in low]


def parse_species_block(raw_text: str) -> dict[str, Any] | None:
    lines = [clean_text(ln) for ln in raw_text.splitlines() if clean_text(ln)]
    if len(lines) < 2:
        return None
    # Typical block starts with UPPERCASE common name (or UNDESCRIBED), then scientific name, SIZE:, family, ID:
    first = lines[0]
    if not (first == "UNDESCRIBED" or (first.isupper() and len(first) >= 3 and "SIZE:" not in first)):
        return None
    if any(skip in first for skip in ("COMMON NAME INDEX", "SCIENTIFIC NAME INDEX")):
        return None

    common_name = None if first == "UNDESCRIBED" else first.title()
    scientific_name = ""
    size = ""
    family = ""
    id_lines = []
    in_id = False

    for ln in lines[1:]:
        if ln.upper().startswith("SIZE:"):
            size = ln.split(":", 1)[1].strip()
            in_id = False
        elif ln.upper().startswith("ID:"):
            in_id = True
            id_lines.append(ln.split(":", 1)[1].strip())
        elif in_id:
            id_lines.append(ln)
        elif not scientific_name:
            scientific_name = ln
        elif not family and ("–" in ln or "-" in ln):
            parts = re.split(r"\s*[–-]\s*", ln)
            family = parts[-1].strip() if len(parts) >= 2 else ln

    description = " ".join(id_lines).strip()
    if not scientific_name and not description:
        return None

    locations = parse_locations(description)
    d_min, d_max = parse_depth_range(description)
    habitats = parse_habitats(description)

    return {
        "common_name": common_name or scientific_name,
        "scientific_name": scientific_name,
        "family": family,
        "size": size,
        "description": description,
        "locations": locations,
        "depth_min_m": d_min,
        "depth_max_m": d_max,
        "habitats": habitats,
    }


def match_image_above_block(
    txt_bbox: tuple[float, float, float, float],
    images: list[dict[str, Any]],
    used_xrefs: set[int],
) -> dict[str, Any] | None:
    """Find the image positioned directly above a species text block."""
    tx0, ty0, tx1, _ = txt_bbox
    t_cx = (tx0 + tx1) / 2.0
    best = None
    best_score = 1e9

    for img in images:
        if img["xref"] in used_xrefs:
            continue
        ix0, iy0, ix1, iy1 = img["bbox"]
        # Image should be above text (or slightly overlapping) and horizontally aligned
        vertical_gap = ty0 - iy1
        if vertical_gap < -15 or vertical_gap > 80:
            continue
        overlap_x = min(tx1, ix1) - max(tx0, ix0)
        if overlap_x < 40:
            continue
        i_cx = (ix0 + ix1) / 2.0
        score = abs(vertical_gap) + 0.5 * abs(t_cx - i_cx)
        if score < best_score:
            best_score = score
            best = img
    return best


def save_webp_from_xref(doc: fitz.Document, xref: int, out_path: Path, max_dim: int = 384) -> bool:
    try:
        base = doc.extract_image(xref)
        img = Image.open(io.BytesIO(base["image"])).convert("RGB")
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        img.save(out_path, "WEBP", quality=82)
        return True
    except Exception:
        return False


def main():
    doc = fitz.open(PDF_PATH)
    section_map = build_section_map(doc)
    records = []
    matched_images = 0

    for page_idx in range(36, 498):  # Pages 37..498
        page_num = page_idx + 1
        page = doc[page_idx]
        raw_imgs = [
            img for img in page.get_image_info(xrefs=True)
            if img.get("width", 0) >= 100 and img.get("height", 0) >= 80
        ]
        used_xrefs: set[int] = set()
        blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), round(b[0], 1)))

        for b_idx, blk in enumerate(blocks):
            if blk[6] != 0:  # text block only
                continue
            parsed = parse_species_block(blk[4])
            if not parsed:
                continue

            img_info = match_image_above_block(blk[:4], raw_imgs, used_xrefs)
            img_rel_path = ""
            if img_info:
                used_xrefs.add(img_info["xref"])
                fname = f"rc_{page_num:03d}_{b_idx:02d}.webp"
                out_path = IMG_DIR / fname
                if save_webp_from_xref(doc, img_info["xref"], out_path):
                    img_rel_path = f"images/reef_creatures/{fname}"
                    matched_images += 1

            records.append({
                "id": f"rc_{page_num:03d}_{b_idx:02d}",
                "source": "reef_creatures_pacific",
                "page": page_num,
                "section": section_map.get(page_num, ""),
                "image": img_rel_path,
                **parsed,
            })

    OUT_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reef Creatures: extracted {len(records)} species, {matched_images} matched photos -> {OUT_JSON}")


if __name__ == "__main__":
    main()
