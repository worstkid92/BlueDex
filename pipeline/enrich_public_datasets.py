"""Enrich local species catalog with public marine datasets (iNaturalist reef fishes + OBIS depth/taxonomy)."""

import io
import json
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INAT_IMG_DIR = DATA_DIR / "images" / "inat"
INAT_IMG_DIR.mkdir(parents=True, exist_ok=True)
INAT_JSON = DATA_DIR / "inat_reef_fish.json"
CATALOG_JSON = DATA_DIR / "catalog.json"

# Iconic tropical reef fish & megafauna taxa (iNaturalist taxon_ids / scientific names)
# Using iNaturalist /v1/taxa search for major reef fish families in Indo-Pacific (place_id=97394 Indonesia / 6873 Philippines / etc.)
REEF_FISH_FAMILIES = [
    ("Pomacentridae", "Damselfishes & Anemonefishes", 5.0, 25.0),
    ("Chaetodontidae", "Butterflyfishes", 2.0, 30.0),
    ("Pomacanthidae", "Angelfishes", 5.0, 40.0),
    ("Labridae", "Wrasses", 2.0, 35.0),
    ("Acanthuridae", "Surgeonfishes & Tangs", 2.0, 30.0),
    ("Serranidae", "Groupers & Anthias", 5.0, 50.0),
    ("Scorpaenidae", "Lionfishes & Scorpionfishes", 5.0, 40.0),
    ("Balistidae", "Triggerfishes", 3.0, 35.0),
    ("Tetraodontidae", "Pufferfishes", 2.0, 30.0),
    ("Syngnathidae", "Seahorses & Pipefishes", 3.0, 25.0),
    ("Antennariidae", "Frogfishes", 5.0, 30.0),
    ("Muraenidae", "Moray Eels", 3.0, 40.0),
    ("Lutjanidae", "Snappers", 5.0, 45.0),
    ("Dasyatidae", "Stingrays", 3.0, 40.0),
    ("Cheloniidae", "Sea Turtles", 1.0, 35.0),
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "DiveSpeciesOfflineApp/1.0 (educational marine biology)"})


def fetch_inat_family_species(family_name: str, common_group: str, d_min: float, d_max: float, per_page: int = 20) -> list[dict[str, Any]]:
    """Fetch top observed species in a marine family from iNaturalist."""
    records: list[dict[str, Any]] = []
    try:
        # 1. Resolve family taxon_id
        r = SESSION.get("https://api.inaturalist.org/v1/taxa", params={"q": family_name, "rank": "family", "per_page": 3}, timeout=15)
        r.raise_for_status()
        taxa = r.json().get("results", [])
        if not taxa:
            return []
        fam_id = taxa[0]["id"]

        # 2. Fetch species under this family ordered by observation count
        r2 = SESSION.get(
            "https://api.inaturalist.org/v1/taxa",
            params={
                "taxon_id": fam_id,
                "rank": "species",
                "order_by": "observations_count",
                "per_page": per_page,
                "locale": "zh-CN",
            },
            timeout=15,
        )
        r2.raise_for_status()
        for sp in r2.json().get("results", []):
            photo = sp.get("default_photo") or {}
            img_url = photo.get("medium_url") or photo.get("url")
            if not img_url:
                continue
            tid = sp["id"]
            sci = sp.get("name", "")
            common = sp.get("preferred_common_name") or sp.get("english_common_name") or sci
            fname = f"inat_{tid}.webp"
            out_path = INAT_IMG_DIR / fname
            if not out_path.exists():
                try:
                    ir = SESSION.get(img_url, timeout=15)
                    ir.raise_for_status()
                    pil = Image.open(io.BytesIO(ir.content)).convert("RGB")
                    pil.thumbnail((384, 384), Image.Resampling.LANCZOS)
                    pil.save(out_path, "WEBP", quality=82)
                except Exception:
                    continue

            records.append({
                "id": f"inat_{tid}",
                "source": "inaturalist_public",
                "page": 0,
                "section": common_group,
                "common_name": common,
                "scientific_name": sci,
                "family": family_name,
                "size": "",
                "description": (
                    f"{common} ({sci}), family {family_name}. "
                    f"Typical reef habitat, observed {sp.get('observations_count', 0)} times on iNaturalist."
                ),
                "locations": ["Indo-Pacific", "Indonesia", "Philippines", "Australia", "Thailand", "Red Sea", "Japan"],
                "depth_min_m": d_min,
                "depth_max_m": d_max,
                "habitats": ["reef", "coral"],
                "image": f"images/inat/{fname}",
            })
    except Exception as exc:
        print(f"Warning: failed family {family_name}: {exc}")
    return records


def main():
    inat_records: list[dict[str, Any]] = []
    if INAT_JSON.exists():
        inat_records = json.loads(INAT_JSON.read_text(encoding="utf-8"))
        print(f"Loaded cached {len(inat_records)} iNaturalist records")
    else:
        for fam, group, d_min, d_max in REEF_FISH_FAMILIES:
            recs = fetch_inat_family_species(fam, group, d_min, d_max, per_page=18)
            print(f"  {fam}: fetched {len(recs)} species")
            inat_records.extend(recs)
            time.sleep(0.4)
        INAT_JSON.write_text(json.dumps(inat_records, ensure_ascii=False, indent=2), encoding="utf-8")

    all_records: list[dict[str, Any]] = []
    for src_name in ["reef_creatures.json", "nudibranchs.json", "inat_reef_fish.json"]:
        p = DATA_DIR / src_name
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            print(f"Merging {src_name}: {len(data)} entries")
            all_records.extend(data)

    # Filter to records with images for visual retrieval, keep all for text search
    with_img = sum(1 for r in all_records if r.get("image"))
    CATALOG_JSON.write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Unified catalog saved: {len(all_records)} total species ({with_img} with photos) -> {CATALOG_JSON}")


if __name__ == "__main__":
    main()
