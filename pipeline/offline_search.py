"""Offline visual + depth/location retrieval with multi-creature region detection."""

import json
import sqlite3
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "marine_species.db"
ONNX_PATH = BASE_DIR / "models" / "mobileclip_s0_image.onnx"
PROMPT_VECS_PATH = BASE_DIR / "models" / "creature_prompt_vecs.json"


def underwater_color_correct(rgb: np.ndarray) -> np.ndarray:
    """Gray-World white balance + mild CLAHE to reduce blue/green underwater cast."""
    img = rgb.astype(np.float32)
    means = img.mean(axis=(0, 1)) + 1e-6
    gray_mean = means.mean()
    scale = np.clip(gray_mean / means, 0.7, 1.5)
    balanced = np.clip(img * scale, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(balanced, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def propose_creature_regions(rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Generate normalized [x0, y0, x1, y1] candidate boxes via saliency + multi-grid."""
    h, w, _ = rgb.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    med = np.median(lab.reshape(-1, 3), axis=0)
    color_dist = np.linalg.norm(lab - med, axis=2)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx * gx + gy * gy)

    saliency = 0.7 * (color_dist / (color_dist.max() + 1e-6)) + 0.3 * (edge_mag / (edge_mag.max() + 1e-6))
    saliency = cv2.GaussianBlur(saliency, (15, 15), 0)
    thresh = np.percentile(saliency, 72)
    mask = (saliency > thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    proposals: list[tuple[float, float, float, float]] = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.08 or bh < h * 0.08:
            continue
        if bw > w * 0.92 and bh > h * 0.92:
            continue
        pad_x, pad_y = int(bw * 0.15), int(bh * 0.15)
        nx0 = max(0.0, (x - pad_x) / w)
        ny0 = max(0.0, (y - pad_y) / h)
        nx1 = min(1.0, (x + bw + pad_x) / w)
        ny1 = min(1.0, (y + bh + pad_y) / h)
        proposals.append((nx0, ny0, nx1, ny1))

    # Add overlapping 2x2 quadrants + center + full frame so off-center & camouflaged creatures are covered
    proposals.extend([
        (0.0, 0.0, 0.58, 0.58),
        (0.42, 0.0, 1.0, 0.58),
        (0.0, 0.42, 0.58, 1.0),
        (0.42, 0.42, 1.0, 1.0),
        (0.20, 0.20, 0.80, 0.80),
        (0.0, 0.0, 1.0, 1.0),
    ])

    # Deduplicate high-IoU proposals
    unique: list[tuple[float, float, float, float]] = []
    for box in proposals:
        if all(box_iou(box, u) < 0.72 for u in unique):
            unique.append(box)
    return unique[:14]


def preprocess_crop(rgb: np.ndarray, box: tuple[float, float, float, float] | None = None, size: int = 256) -> np.ndarray:
    h, w, _ = rgb.shape
    if box is not None:
        x0, y0 = int(box[0] * w), int(box[1] * h)
        x1, y1 = int(box[2] * w), int(box[3] * h)
        crop = rgb[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    else:
        crop = rgb
    pil = Image.fromarray(crop)
    cw, ch = pil.size
    m = min(cw, ch)
    left, top = (cw - m) // 2, (ch - m) // 2
    pil = pil.crop((left, top, left + m, top + m)).resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


def _load_db_embeddings():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, common_name, scientific_name, family, section, size, description, "
        "locations_json, depth_min_m, depth_max_m, image, embedding FROM species WHERE embedding IS NOT NULL"
    ).fetchall()
    conn.close()
    parsed = []
    for r in rows:
        emb_blob = r[11]
        vec = np.array(struct.unpack(f"<{len(emb_blob) // 4}f", emb_blob), dtype=np.float32)
        parsed.append((*r[:11], vec))
    return parsed


def _rank_embedding(
    q_emb: np.ndarray,
    db_rows: list[tuple[Any, ...]],
    depth_m: float | None,
    location: str | None,
    top_k: int,
) -> list[dict[str, Any]]:
    loc_q = (location or "").strip().lower()
    results = []
    for rid, cname, sname, fam, sec, sz, desc, locs_j, d_min, d_max, img_rel, vec in db_rows:
        vis_sim = float(np.dot(q_emb, vec))
        bonus = 0.0
        locs = json.loads(locs_j or "[]")
        if loc_q:
            low_locs = [x.lower() for x in locs]
            if any(loc_q in x or x in loc_q for x in low_locs):
                bonus += 0.06
            elif any(x in ("indo-pacific", "west pacific", "pacific ocean") for x in low_locs):
                bonus += 0.015
        if depth_m is not None and d_min is not None and d_max is not None:
            if d_min <= depth_m <= d_max:
                bonus += 0.04
            elif depth_m < d_min - 15 or depth_m > d_max + 20:
                bonus -= 0.04
        results.append({
            "id": rid,
            "score": round(vis_sim + bonus, 4),
            "visual_sim": round(vis_sim, 4),
            "common_name": cname,
            "scientific_name": sname,
            "family": fam,
            "section": sec,
            "depth_range": f"{d_min}-{d_max}m" if d_min is not None else "unknown",
            "locations": locs,
            "image": img_rel,
            "description": desc[:160],
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def search_species(
    image_path: Path,
    depth_m: float | None = None,
    location: str | None = None,
    top_k: int = 5,
    enhance: bool = True,
) -> list[dict[str, Any]]:
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    rgb = np.array(Image.open(image_path).convert("RGB"))
    if enhance:
        rgb = underwater_color_correct(rgb)
    inp = preprocess_crop(rgb, None, size=256)
    q_emb = sess.run(["embedding"], {"image": inp})[0][0]
    q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
    return _rank_embedding(q_emb, _load_db_embeddings(), depth_m, location, top_k)


def identify_multi(
    image_path: Path,
    depth_m: float | None = None,
    location: str | None = None,
    top_k: int = 3,
    max_creatures: int = 4,
    enhance: bool = True,
) -> list[dict[str, Any]]:
    """Detect and identify multiple or off-center marine creatures in one photo."""
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    rgb = np.array(Image.open(image_path).convert("RGB"))
    if enhance:
        rgb = underwater_color_correct(rgb)

    fg_vec = bg_vec = None
    if PROMPT_VECS_PATH.exists():
        vecs = json.loads(PROMPT_VECS_PATH.read_text(encoding="utf-8"))
        fg_vec = np.array(vecs["foreground"], dtype=np.float32)
        bg_vec = np.array(vecs["background"], dtype=np.float32)

    db_rows = _load_db_embeddings()
    boxes = propose_creature_regions(rgb)

    scored_regions = []
    for box in boxes:
        inp = preprocess_crop(rgb, box, size=256)
        q_emb = sess.run(["embedding"], {"image": inp})[0][0]
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
        fg_margin = float(np.dot(q_emb, fg_vec) - np.dot(q_emb, bg_vec)) if fg_vec is not None else 0.0
        candidates = _rank_embedding(q_emb, db_rows, depth_m, location, top_k)
        top_sim = candidates[0]["visual_sim"] if candidates else 0.0
        # Prefer tight localized boxes over full frame when scores are close
        area = (box[2] - box[0]) * (box[3] - box[1])
        loc_bonus = 0.02 if area < 0.65 else 0.0
        det_score = fg_margin + 0.6 * top_sim + loc_bonus
        scored_regions.append({
            "bbox": [round(v, 3) for v in box],
            "fg_margin": round(fg_margin, 4),
            "det_score": round(det_score, 4),
            "candidates": candidates,
        })

    # Filter out obvious empty water/sand regions if we have better foreground ones
    fg_regions = [r for r in scored_regions if r["fg_margin"] > -0.02]
    pool = fg_regions if fg_regions else scored_regions
    pool.sort(key=lambda r: r["det_score"], reverse=True)

    # Greedy NMS across boxes & avoid duplicate full-frame + sub-box redundancy
    kept = []
    for reg in pool:
        if all(box_iou(tuple(reg["bbox"]), tuple(k["bbox"])) < 0.42 for k in kept):
            kept.append(reg)
        if len(kept) >= max_creatures:
            break
    return kept


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python offline_search.py <image_path> [depth_m] [location]")
        sys.exit(1)
    img_p = Path(sys.argv[1])
    d_m = float(sys.argv[2]) if len(sys.argv) > 2 else None
    loc = sys.argv[3] if len(sys.argv) > 3 else None
    for idx, det in enumerate(identify_multi(img_p, d_m, loc), 1):
        top = det["candidates"][0]
        print(f"Creature #{idx} bbox={det['bbox']} fg={det['fg_margin']} -> {top['common_name']} ({top['scientific_name']}, sim={top['visual_sim']})")
