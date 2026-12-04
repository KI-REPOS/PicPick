---
description: "PicPick: bootstrap the repo skeleton (run first)"
agent: agent
---
You are building PicPick V2, a local-first photo culling app, in this repository.

First read, in order: `.github/copilot-instructions.md`, `docs/ARCHITECTURE.md`, `docs/SPEC_V2.md`, `docs/schema_v2_proposed.sql`, then skim `legacy/wedpick.py` and `legacy/index.html` (reference only, do not edit or import).

Do NOT write feature code yet. Task: create the project skeleton only.
1. `pyproject.toml` (Python >=3.11, package `picpick`, console script `picpick`, pytest config). Core dependencies only: numpy, pillow, fastapi, uvicorn, pydantic, tqdm. Put heavy ML deps (torch, open_clip_torch, insightface, onnxruntime-gpu, mediapipe, opencv-python, scikit-learn, faiss-cpu) in optional extras `ml`, `face`, `index`. Do not pin versions you are unsure of; note anything unverified.
2. The package directory tree from `docs/ARCHITECTURE.md` section 10, each package with `__init__.py` and a one-line docstring stating what it owns and must not do (see SPEC_V2 section 7 table).
3. `tests/` with `conftest.py` providing a synthetic-image factory fixture (Pillow, writes JPEG/PNG with optional EXIF DateTimeOriginal and orientation into `tmp_path`).
4. `.gitignore` (venv, caches, `_picpick/`, `*.db`, model files).
5. A `README.md` with setup steps for Windows and how to run tests.
6. Update `docs/PROGRESS.md`.

Then run `pytest` and show me the result. Finish with a short list of anything you were unsure about. Ask me before deviating from the docs.
