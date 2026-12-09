<div align="center">
  <img src="docs/cover.jpg" width="320" alt="BlueDex Cover" style="border-radius: 24px;" />
  <h1>BlueDex · 深蓝图鉴</h1>
  <p><strong>Offline-first Android underwater species ID &amp; dive Pokédex</strong></p>
  <p>Identify reef fish, nudibranchs &amp; marine invertebrates by photo, water depth, and dive site — completely offline on dive boats, with optional BYO-API-Key Vision LLM refinement.</p>
</div>

---

## Key Features

- **100% Offline Identification (`MobileCLIP2-S0` ONNX + SQLite)**
  - Pre-packaged with **2,284 marine species** (**2,007 with reference photos**) across tropical Pacific reef invertebrates, nudibranchs, and common reef fishes &amp; sea turtles.
  - Runs on-device via `onnxruntime-android` with 512-d vector cosine similarity + SQLite FTS5 keyword search.
- **Multi-Creature &amp; Off-Center Detection + Tap-to-Inspect**
  - Uses fast color-contrast &amp; edge saliency proposals + overlapping quadrant crops + foreground/background scoring to locate **multiple or off-center creatures** in a single photo.
  - Draws interactive bounding boxes (`#1`, `#2`, ...) and lets you **tap anywhere on the photo** to inspect a tiny camouflaged critter.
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
│       │   ├── marine_species.db                 # SQLite + FTS5 + 512-d embeddings (2,284 species)
│       │   ├── models/mobileclip_s0_image.onnx   # Self-contained MobileCLIP2-S0 image encoder
│       │   ├── models/creature_prompt_vecs.json  # Foreground vs. background prompt vectors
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

1. Open `android/` in **Android Studio** (AGP `8.5.2`, `compileSdk 35`, `minSdk 26`).
2. Let Gradle sync dependencies (`onnxruntime-android`, `okhttp`, Jetpack Compose Material 3).
3. Click **Build > Build Bundle(s) / APK(s) > Build APK(s)** or **Run** directly on your Android device.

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
