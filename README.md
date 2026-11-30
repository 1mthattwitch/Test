# Pose Finder

Find photos where a person faces the same way as your reference: head turn/tilt, eye gaze and shoulder angle. Searches folders you choose (offline) and optionally the web. Built for picking replacement photos for Photoshop work.

## First-time setup
See **START-HERE.txt** (Python + Git install, GitHub sign-in, L: drive models).

## Run (Windows)
1. Install Python 3.11+ (tick "Add to PATH").
2. Double-click `run.bat`. It first checks GitHub for updates (your settings and data are never touched), installs packages when needed, then opens http://127.0.0.1:8765.
3. After that first run everything local works with no internet. To pre-download models: `run.bat --fetch-models`.

## Use
Quick tour: drop a reference photo, check the **Pose model** (3D mannequin) shows the pose you expect (drag it to change it; results re-rank live), then search. Cards show how far off turn/nod are and how much to rotate the photo; hover a card to compare its pose with yours; **Fix pose** corrects a wrong estimate. Accuracy details: `docs/accuracy.md`.

1. Drop a reference photo. Its turn/nod/tilt, gaze and body angle fill the sliders and pose the 3D model; drag the model or the sliders to change the target, or pose it by hand with no photo.
2. Tick what must match (head / gaze / body) and set weights. Head tilt is off by default because you can rotate the photo; tick "Also match head tilt" to include it. Tolerance is the angle error that scores 50%.
3. Add folders, click **Index folders** (once per folder; unchanged files are skipped next time), and/or tick a web source and type a query.
4. **Search**. Cards show match %, the measured angles, and tags:
   - **flip in Photoshop**: matches only when mirrored (Edit > Transform > Flip Horizontal). Untick "Allow mirrored" to hide these.
   - **low-res face**: face under 200 px wide.
5. **Open**, **Show file**, or **Export** (copies to `exports/`). Web downloads are kept in `cache/`.

## Web sources
- **DuckDuckGo**: no key needed.
- **Google**: Programmable Search API. Put `api_key` and `cx` in `config.local.toml` under `[google]` (free quota about 100 queries/day).
- Offline: web sources report an error note and folder search carries on. Web images may be copyrighted; check licensing before use.

## Local AI (optional)
Geometry (MediaPipe) does the precise angles. A local vision-language model can re-rank the top N results from a plain-English description ("looking over her left shoulder, chin down") and caption them. VLMs are weak at exact degrees, so they re-rank rather than replace the numbers.
Install [Ollama](https://ollama.com), pull a model, and pick it in the UI (or LM Studio / llama.cpp via `api = "openai"` in `config.toml`):

| Model | Pull | Good for |
|---|---|---|
| Qwen2.5-VL 7B | `ollama pull qwen2.5vl:7b` | Best all-round on pose/spatial; ~8 GB VRAM |
| Gemma 3 4B | `ollama pull gemma3:4b` | Laptops and small GPUs |
| MiniCPM-V | `ollama pull minicpm-v` | Detail, small faces |
| Llama 3.2 Vision 11B | `ollama pull llama3.2-vision` | 12+ GB VRAM |
| Moondream | `ollama pull moondream` | CPU-only, fast captions; weaker on subtle angles |

Newer models appear regularly; any Ollama vision model should work.

## Same-person filter (optional)
`pip install insightface onnxruntime`, then tick "Same person only" (compares the reference face with the shortlist).

## Accuracy
Head pose is typically within a few degrees on clear faces. Gaze is approximate (5-10 degrees) and fails with sunglasses or closed eyes. Body angle is a shoulder-line estimate from a single photo and is rough (measured errors of 10-20 degrees on frontal shots); shoulder tilt is more reliable than body turn, so give body a low weight. Profile views and heavy occlusion can fail face detection.

## Tests
`pip install pytest httpx` then `pytest`. The real-photo tests are skipped unless `POSEFINDER_SAMPLES` points to a folder of face photos (not included; they are third-party images). `node tests/ui_smoke.js <folder> <reference.jpg> <shot-dir>` runs a headless-browser check against a running server (needs Playwright). `run.bat` has not been tested on Windows.

## Releasing updates (maintainer)
`run.bat` pulls `main` from GitHub on every launch. Push to `main` to ship a change. `python scripts/build_zip.py` builds `dist/PoseFinder-windows.zip` (app + models + git metadata, no credentials).
