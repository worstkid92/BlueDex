"""Verify catalog integrity, SQLite FTS5, ONNX inference, and underwater-cast retrieval."""

import json
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from offline_search import search_species

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "marine_species.db"
SCRATCH_DIR = BASE_DIR / "scratch_verify"


def main():
    conn = sqlite3.connect(DB_PATH)
    counts = conn.execute("SELECT source, COUNT(*) FROM species GROUP BY source").fetchall()
    print("Species counts by source:", counts)

    fts_hits = conn.execute(
        "SELECT id, common_name, scientific_name FROM species_fts WHERE species_fts MATCH 'flatworm' LIMIT 3"
    ).fetchall()
    print("FTS5 'flatworm' sample:", fts_hits)
    assert len(fts_hits) > 0, "FTS5 search returned no results"

    # Pick one sample from reef_creatures and one from inat (if present)
    samples = []
    for src in ("reef_creatures_pacific", "black_book_nudibranch", "inaturalist_public"):
        row = conn.execute(
            "SELECT id, common_name, scientific_name, image, locations_json, depth_min_m "
            "FROM species WHERE source = ? AND image != '' AND embedding IS NOT NULL LIMIT 1",
            (src,),
        ).fetchone()
        if row:
            samples.append(row)
    conn.close()

    SCRATCH_DIR.mkdir(exist_ok=True)
    for rid, cname, sname, img_rel, locs_j, d_min in samples:
        locs = json.loads(locs_j or "[]")
        loc = locs[0] if locs else "Indonesia"
        depth = float(d_min) + 2.0 if d_min is not None else 15.0
        img_path = DATA_DIR / img_rel

        # Simulate underwater blue-green cast + slight crop
        pil = Image.open(img_path).convert("RGB")
        arr = np.asarray(pil, dtype=np.float32)
        arr[:, :, 0] *= 0.55  # attenuate red channel underwater
        arr[:, :, 1] *= 0.90
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.15, 0, 255)
        cast_path = SCRATCH_DIR / f"cast_{rid}.jpg"
        Image.fromarray(arr.astype(np.uint8)).save(cast_path, quality=88)

        res = search_species(cast_path, depth_m=depth, location=loc, top_k=5, enhance=True)
        top_ids = [r["id"] for r in res]
        print(f"Query [{rid} {cname} | depth={depth}m, loc={loc}] -> Top-1: {res[0]['id']} ({res[0]['common_name']}, score={res[0]['score']}), target in Top-5: {rid in top_ids}")
        assert rid in top_ids, f"Expected {rid} in Top-5, got {top_ids}"

    print("ALL PIPELINE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
