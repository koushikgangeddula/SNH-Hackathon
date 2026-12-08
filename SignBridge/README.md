# SignBridge AI
A mobile communication desk for SNH’26 SenseFusion. Capture a bounded turn, inspect its evidence, correct a suggestion and confirm the message. The demo has real CPU hand detection, a small experimental isolated-ISL recognizer, two trained English keyword models and a missing-wrist estimator. A local FastAPI host runs ML; a browser on the phone handles capture, review and optional history.

## Run the included release
Use Python 3.12 on an x86-64 Linux host. Native MediaPipe/OpenCV libraries require libGL and GLib. On Debian also install libportaudio2. Start in this folder:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m uvicorn app.main:app --port 8000
```
Open http://127.0.0.1:8000 on the same computer. Choose **Replay a recorded keyword**, then **Capture**. The browser sends a real held-out recording to the running model. Confirm the returned word, edit it in conversation, or speak the confirmed text. Weights are bundled and this path needs no external inference API or dataset download.

For an Android phone, run the same server on your computer and use USB debugging with `adb reverse tcp:8000 tcp:8000`. Open http://localhost:8000 in the phone's browser. Alternatively deploy on a trusted HTTPS origin. A plain LAN IP over HTTP generally cannot request camera or microphone. Phone hardware and TalkBack acceptance testing remain outstanding. The Dockerfile targets the same runtime: `docker build -t signbridge .` then `docker run --rm -p 127.0.0.1:8000:8000 signbridge`. Container execution was not verified here.

## Inspect the deliverables
| Start here | What it contains |
|---|---|
| docs/RESEARCH.md | Dated literature, implementation and product comparisons, data rights and limitations |
| docs/DESIGN.md and docs/ENGINEERING.md | Product requirements, roadmap, architecture, data flow, state diagram, routing, fusion, model/data cards and storage schema |
| docs/EVALUATION.md | Eight experiments, fault outcomes, measurement definitions, controls and missing measurements |
| docs/REVIEW.md | Reviewer scores, objections, demo script, interview explanation and release checklist |
| docs/openapi.json or /docs | API specification |
| docs/technical-briefing.html | Offline presentation for technical judges |
| results/ | Training reports, split manifest, derived temporal features, recorded trials, actual browser screenshot and plots |
| models/ | Versioned inference artifacts; see SHA256SUMS |
| app/, web/, ml/, tests/, tools/ | Serving, mobile client, model training and controlled experiments, tests and verified data acquisition |

## Reproduce the evidence
```bash
python -m pip install -r requirements-eval.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m tools.fetch speech libras thumb
python -m ml.train_audio data/speech.zip
python -m ml.train_tracker data/libras.zip
python -m ml.train_sign results/amrita-features.npz
python -m ml.fit_wrist
python -m ml.experiments data/speech.zip data/thumb.jpg
python -m ml.paired data/thumb.jpg
```
The sign command starts from the included derived features. To reproduce extraction from the 1.46 GB original archive use `python -m tools.fetch amrita` then `python -m ml.train_sign results/amrita-features.npz --archive data/amrita.zip`. Logs and model files in a reproduction checkout will be regenerated. Absolute timings vary with hardware, library build and system load. To run the mobile browser workflow start the server in a second terminal, run `playwright install chromium` then `python -m tests.browser http://127.0.0.1:8000`. You may set CHROMIUM_PATH to an installed Chrome headless executable. For offline fallback, first load the app while connected. Browser dictation can contact the browser provider; the recorded-keyword and ISL paths use the configured host only.

## Boundaries of this demonstration
A shortcut gesture is an agreed control. The ISL model covers three isolated words and unknown. The model-level ISL F1 was .536; the live API abstained on all 12 held-out signing clips. Use the speech/shortcut paths for a working communication demo. Full conversation translation, clinical use, native Android packaging, battery profiling, large-population calibration and proof of everyday accessibility are outside the evidence in this release. See the strict review before presenting performance claims.
