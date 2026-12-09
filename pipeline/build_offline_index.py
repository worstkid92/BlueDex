"""Build on-device ONNX image encoder and SQLite vector + FTS5 database."""

import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
import onnx
import open_clip
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CATALOG_JSON = DATA_DIR / "catalog.json"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

ONNX_FP32 = MODELS_DIR / "mobileclip_s0_image.onnx"
ONNX_INT8 = MODELS_DIR / "mobileclip_s0_image_int8.onnx"
DB_PATH = DATA_DIR / "marine_species.db"

MODEL_NAME = "MobileCLIP2-S0"
PRETRAINED = "dfndr2b"


class ImageEncoderWrapper(torch.nn.Module):
    def __init__(self, clip_model: torch.nn.Module):
        super().__init__()
        self.visual = clip_model.visual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.visual(x)
        return feat / feat.norm(dim=-1, keepdim=True)


def export_onnx(model: torch.nn.Module, img_size: int = 256) -> None:
    wrapper = ImageEncoderWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        wrapper,
        dummy,
        str(ONNX_FP32),
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
    )
    onnx.checker.check_model(str(ONNX_FP32))
    quantize_dynamic(
        model_input=str(ONNX_FP32),
        model_output=str(ONNX_INT8),
        weight_type=QuantType.QUInt8,
    )
    print(
        f"Exported ONNX: {ONNX_FP32.name} ({ONNX_FP32.stat().st_size / 1e6:.1f} MB), "
        f"{ONNX_INT8.name} ({ONNX_INT8.stat().st_size / 1e6:.1f} MB)"
    )


def pack_vec(vec: np.ndarray) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec.astype(np.float32).tolist())


def main():
    if not CATALOG_JSON.exists():
        raise FileNotFoundError(f"Missing {CATALOG_JSON}. Run extraction/enrichment first.")

    catalog = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    print(f"Loaded {len(catalog)} catalog records")

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.eval()

    # Determine input resolution from preprocess
    img_size = 256
    for t in getattr(preprocess, "transforms", []):
        if hasattr(t, "size"):
            s = t.size
            img_size = s[0] if isinstance(s, (tuple, list)) else int(s)
            break

    export_onnx(model, img_size=img_size)

    # Compute embeddings in batches
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    img_records = [r for r in catalog if r.get("image") and (DATA_DIR / r["image"]).exists()]
    print(f"Encoding {len(img_records)} species photos on {device}...")

    embeddings: dict[str, bytes] = {}
    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(img_records), batch_size):
            batch = img_records[i : i + batch_size]
            tensors = []
            valid_ids = []
            for r in batch:
                try:
                    pil = Image.open(DATA_DIR / r["image"]).convert("RGB")
                    tensors.append(preprocess(pil))
                    valid_ids.append(r["id"])
                except Exception:
                    continue
            if not tensors:
                continue
            inp = torch.stack(tensors).to(device)
            feats = model.encode_image(inp)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            for rid, vec in zip(valid_ids, feats.cpu().numpy()):
                embeddings[rid] = pack_vec(vec)

    # Build SQLite DB
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE species (
            id TEXT PRIMARY KEY,
            source TEXT,
            page INTEGER,
            section TEXT,
            common_name TEXT,
            scientific_name TEXT,
            family TEXT,
            size TEXT,
            description TEXT,
            locations_json TEXT,
            depth_min_m REAL,
            depth_max_m REAL,
            habitats_json TEXT,
            image TEXT,
            embedding BLOB
        )
        """
    )
    cur.execute(
        """
        CREATE VIRTUAL TABLE species_fts USING fts5(
            id UNINDEXED,
            common_name,
            scientific_name,
            family,
            section,
            description,
            locations
        )
        """
    )

    for r in catalog:
        locs = r.get("locations") or []
        habs = r.get("habitats") or []
        emb = embeddings.get(r["id"])
        cur.execute(
            """
            INSERT INTO species VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                r["id"],
                r.get("source", ""),
                r.get("page", 0),
                r.get("section", ""),
                r.get("common_name", ""),
                r.get("scientific_name", ""),
                r.get("family", ""),
                r.get("size", ""),
                r.get("description", ""),
                json.dumps(locs, ensure_ascii=False),
                r.get("depth_min_m"),
                r.get("depth_max_m"),
                json.dumps(habs, ensure_ascii=False),
                r.get("image", ""),
                emb,
            ),
        )
        cur.execute(
            "INSERT INTO species_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                r["id"],
                r.get("common_name", ""),
                r.get("scientific_name", ""),
                r.get("family", ""),
                r.get("section", ""),
                r.get("description", ""),
                " ".join(locs),
            ),
        )

    conn.commit()
    conn.close()
    print(f"Built SQLite DB: {DB_PATH} ({DB_PATH.stat().st_size / 1e6:.1f} MB), {len(embeddings)} embeddings")


if __name__ == "__main__":
    main()
