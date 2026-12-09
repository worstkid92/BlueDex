"""Copy offline SQLite DB, compressed WebP images, and quantized ONNX model into Android assets."""

import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "android" / "app" / "src" / "main" / "assets"


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    db_src = DATA_DIR / "marine_species.db"
    onnx_src = MODELS_DIR / "mobileclip_s0_image.onnx"
    img_src = DATA_DIR / "images"

    if not db_src.exists():
        raise FileNotFoundError(f"Missing {db_src}")
    if not onnx_src.exists():
        raise FileNotFoundError(f"Missing {onnx_src}")

    shutil.copy2(db_src, ASSETS_DIR / "marine_species.db")
    (ASSETS_DIR / "models").mkdir(exist_ok=True)
    shutil.copy2(onnx_src, ASSETS_DIR / "models" / "mobileclip_s0_image.onnx")
    prompt_vecs_src = MODELS_DIR / "creature_prompt_vecs.json"
    if prompt_vecs_src.exists():
        shutil.copy2(prompt_vecs_src, ASSETS_DIR / "models" / "creature_prompt_vecs.json")

    dst_img = ASSETS_DIR / "images"
    if dst_img.exists():
        shutil.rmtree(dst_img)
    shutil.copytree(img_src, dst_img)

    total_bytes = sum(p.stat().st_size for p in ASSETS_DIR.rglob("*") if p.is_file())
    print(f"Synced Android assets to {ASSETS_DIR} (total {total_bytes / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
