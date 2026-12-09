"""Extract nudibranch photos, captions, and behavior context from Black Book Nudibranch PDF."""

import io
import json
import re
from pathlib import Path
from typing import Any

import cv2
import fitz
import numpy as np
import pytesseract
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "574251706-Black-Book-Nudibranch.pdf"
OUT_DIR = BASE_DIR / "data"
IMG_DIR = OUT_DIR / "images" / "nudibranchs"
IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "nudibranchs.json"

BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+(?:[a-z]{3,}|sp\.?\s*\d*))\b")
STOP_WORDS = {
    "The", "This", "That", "These", "Those", "Although", "Because", "However",
    "When", "While", "Some", "Many", "Most", "Other", "Figure", "Chapter",
    "Classification", "Feeding", "Defense", "Reproduction", "Locomotion",
    "Nudibranch", "Behavior", "Pacific", "Ocean", "Indo", "Photo",
}


def detect_photo_boxes(rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect rectangular photo regions on a scanned book page."""
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Non-white / colored mask; photos have rich color or dark tones
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((gray < 232) | (hsv[:, :, 1] > 25)).astype(np.uint8) * 255
    # Close small gaps inside photos, open to remove thin text lines
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Filter out small artifacts, headers, and full-page borders
        if bw < 160 or bh < 120:
            continue
        if bw > w * 0.95 and bh > h * 0.92:
            continue
        crop = rgb[y : y + bh, x : x + bw]
        if float(np.std(crop)) < 18.0:
            continue
        boxes.append((x, y, x + bw, y + bh))

    boxes.sort(key=lambda b: (b[1] // 100, b[0]))
    return boxes


def extract_species_name(caption_text: str) -> str:
    for m in BINOMIAL_RE.finditer(caption_text):
        cand = re.sub(r"\s+", " ", m.group(1)).strip()
        first = cand.split()[0]
        if first not in STOP_WORDS:
            return cand
    return ""


def ocr_region(rgb: np.ndarray, box: tuple[int, int, int, int]) -> str:
    h, w, _ = rgb.shape
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 - x0 < 30 or y1 - y0 < 15:
        return ""
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    txt = pytesseract.image_to_string(crop, config="--psm 6")
    return re.sub(r"\s+", " ", txt).strip()


def main():
    doc = fitz.open(PDF_PATH)
    records: list[dict[str, Any]] = []
    saved_imgs = 0

    for page_idx in range(7, len(doc)):  # Skip front matter (pages 1..7)
        page_num = page_idx + 1
        pix = doc[page_idx].get_pixmap(dpi=150)
        pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        rgb = np.array(pil_img)
        h, w, _ = rgb.shape

        boxes = detect_photo_boxes(rgb)
        if not boxes:
            continue

        # OCR top strip for chapter/section name
        header_txt = ocr_region(rgb, (0, 0, w, int(h * 0.10)))
        section = header_txt[:60] if header_txt else "Nudibranch Behavior"

        for b_idx, (x0, y0, x1, y1) in enumerate(boxes):
            # Look for caption below and above the photo
            below_txt = ocr_region(rgb, (max(0, x0 - 20), y1, min(w, x1 + 40), min(h, y1 + 95)))
            above_txt = ocr_region(rgb, (max(0, x0 - 20), max(0, y0 - 75), min(w, x1 + 40), y0))
            caption = below_txt or above_txt
            sci_name = extract_species_name(below_txt) or extract_species_name(above_txt)

            # Save cropped photo as WebP
            fname = f"nudi_{page_num:03d}_{b_idx:02d}.webp"
            out_path = IMG_DIR / fname
            crop_pil = pil_img.crop((x0, y0, x1, y1))
            crop_pil.thumbnail((384, 384), Image.Resampling.LANCZOS)
            crop_pil.save(out_path, "WEBP", quality=82)
            saved_imgs += 1

            records.append({
                "id": f"nudi_{page_num:03d}_{b_idx:02d}",
                "source": "black_book_nudibranch",
                "page": page_num,
                "section": section,
                "common_name": sci_name or f"Nudibranch (p.{page_num})",
                "scientific_name": sci_name,
                "family": "Nudibranchia / Opisthobranchia",
                "size": "",
                "description": caption,
                "locations": ["Indo-Pacific", "Pacific Ocean"],
                "depth_min_m": None,
                "depth_max_m": None,
                "habitats": ["reef", "nudibranch"],
                "image": f"images/nudibranchs/{fname}",
            })

    OUT_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Nudibranchs: extracted {len(records)} photo records, {saved_imgs} images -> {OUT_JSON}")


if __name__ == "__main__":
    main()
