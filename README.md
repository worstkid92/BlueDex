<div align="center">
  <img src="docs/cover.jpg" width="320" alt="BlueDex Cover" style="border-radius: 24px;" />
  <h1>BlueDex · 深蓝图鉴</h1>
  <p><strong>Offline-first Android underwater species ID &amp; dive Pokédex</strong></p>
  <p>Identify reef fish, nudibranchs &amp; marine invertebrates by photo, water depth, and dive site — completely offline on dive boats, with optional BYO-API-Key Vision LLM refinement.</p>
</div>

---

## Key Features

- **100% Offline Identification (DINOv2 ONNX + SQLite)**
  - Pre-packaged with **2,284 marine species** (**2,007 with reference photos**) across tropical Pacific reef invertebrates, nudibranchs, and common reef fishes &amp; sea turtles.
  - Runs on-device via `onnxruntime-android`. Default backbone is **DINOv2-S** (384-d, ~44 MB); an opt-in **High Precision** mode swaps in **DINOv2-B** (768-d, ~173 MB) and re-embeds only the winning crop.
  - Matching uses a multi-reference kNN index (`multiref.bin` / `multiref_b.bin`) plus SQLite FTS5 keyword search, reranked by depth and dive site.
  - When species confidence is low the UI falls back to an honest **class-level guess** (e.g. "Polychaeta, ~62%") instead of inventing a species.
- **Multi-Creature, Manual Box & AI Auto-Box**
  - **Tap** anywhere to inspect a tiny camouflaged critter (fixed 0.45-of-short-side window).
  - **Long-press and drag** to draw your own box around exactly the animal you mean.
  - **AI 自动框** asks your configured Vision LLM to return a normalized subject box, then crops and re-identifies — useful when the subject is small or two creatures share the frame.
- **Depth &amp; Dive-Site Reranking**
  - Factors in your dive **depth (meters)** and **location/region** (e.g., Indonesia, Philippines, Palau, Thailand, Red Sea) to boost locally plausible species.
- **Underwater Color Restoration**
  - Built-in Gray-World white-balance enhancement (toggleable in Settings) to counteract blue/green underwater color cast before matching.
- **Optional Online Vision LLM (BYO API Key)**
  - Configure your own `Base URL`, `Model`, and `API Key` (presets for **Google Gemini**, **OpenAI**, and **Qwen-VL**).
  - Sends the photo + depth/location + offline Top-K candidates as RAG context for species verification, morphological explanation, and safety notes.

---

## Project Structure

```text
├── android/                  # Kotlin + Jetpack Compose Android app (ready to open in Android Studio)
│   └── app/src/main/
│       ├── assets/
│       │   ├── marine_species.db                 # SQLite + FTS5 + embeddings (2,284 species)
│       │   ├── models/dinov2s_fp16.onnx          # Default backbone, 384-d (~44 MB, Git LFS)
│       │   ├── models/dinov2b_fp16.onnx          # High-precision backbone, 768-d (~173 MB, Git LFS)
│       │   ├── multiref.bin                      # Multi-reference kNN index (384-d)
│       │   ├── multiref_b.bin                    # Multi-reference kNN index (768-d)
│       │   ├── taxonomy.json                     # Kingdom→class fallback tree
│       │   └── images/                           # 2,007 compressed WebP reference photos
│       └── java/com/reef/speciesid/
├── pipeline/                 # Python scripts for PDF extraction, iNaturalist enrichment & ONNX export
│   ├── extract_reef_creatures.py
│   ├── extract_nudibranchs.py
│   ├── enrich_public_datasets.py
│   ├── build_offline_index.py
│   ├── offline_search.py
│   ├── sync_android_assets.py
│   └── verify_pipeline.py
├── app/                      # Lightweight static web prototype
└── docs/cover.jpg            # App cover artwork
```

---

## Build the Android App

**The two ONNX backbones are stored with Git LFS** (~208 MB total). Install LFS before cloning so the
model files materialize instead of becoming 130-byte pointer stubs:

```bash
git lfs install
git clone https://github.com/worstkid92/BlueDex.git
```

1. Open `android/` in **Android Studio** (AGP `8.5.2`, `compileSdk 35`, `minSdk 26`).
2. Let Gradle sync dependencies (`onnxruntime-android`, `okhttp`, Jetpack Compose Material 3).
3. Click **Build > Build Bundle(s) / Build APK(s) > Build APK(s)** or **Run** directly on your Android device.

## Prebuilt APK

Don't want to build? Grab the ready-to-install debug APK from the
[**Releases page**](https://github.com/worstkid92/BlueDex/releases/latest).

It is a **fully self-contained ~396 MB** package — both DINOv2 backbones, the species database, the
reference images and both kNN indexes are already inside, so the app identifies species with **no
network access at all**. Requires Android 8.0+ (minSdk 26); ships `arm64-v8a`, `armeabi-v7a`
and `x86` native libraries.

The APK is a debug build signed with the standard Android debug key, intended for sideloading and testing.

---

## Rebuild the Offline Index (Optional)

If you add more field-guide PDFs or public datasets:

```bash
python3 -m venv .venv
.venv/bin/pip install pymupdf pillow pytesseract opencv-python-headless numpy onnxruntime onnx open-clip-torch requests
.venv/bin/python pipeline/extract_reef_creatures.py
.venv/bin/python pipeline/extract_nudibranchs.py
.venv/bin/python pipeline/enrich_public_datasets.py
.venv/bin/python pipeline/build_offline_index.py
.venv/bin/python pipeline/sync_android_assets.py
.venv/bin/python pipeline/verify_pipeline.py
```
