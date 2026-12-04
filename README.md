# PicPick

**Local-first photo curation for photographers.**

PicPick organizes a shoot into moments, surfaces explainable image evidence,
and helps you build a reviewable selection. It supports the photographer's
judgment; it does not make final decisions for you.

> **Prototype status:** Scores and recommendations are provisional and have not
> been calibrated against studio preferences. Always review the photos and make
> final selections yourself.

## What PicPick can do

- Create and manage local projects for photo libraries.
- Scan JPEG and PNG files, record metadata, and report unsupported or corrupt
  files rather than silently treating them as analyzed.
- Prepare thumbnails and proxies without changing original photo bytes.
- Group related frames into moments using available time and visual evidence.
- Let you choose processing options: organize moments, analyze faces, score
  available evidence, or run all analysis. Scanning and image preparation are
  added as prerequisites when needed.
- Review moments, score details, face groups, and recommendations; save your
  own decisions separately from model output.
- Produce a primary and score-ordered alternatives for each eligible moment,
  alongside a diverse album-level selection.
- Export selected original files or filename/path lists with a report.

## Screenshots

The screenshots show the Studio interface without any client photos.

<details>
<summary>Studio home</summary>

![PicPick Studio home screen](./docs/screenshots/studio-home.png)
</details>

<details>
<summary>Processing options and anonymous face-group tools</summary>

![PicPick processing options](./docs/screenshots/studio-processing.png)
</details>

## Install

Download or clone the **whole project**, then run these commands from its root
directory in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The root `requirements.txt` is not empty: its `-e .` line tells pip to install
PicPick from the current source directory. Pip reads the core dependencies from
[`pyproject.toml`](./pyproject.toml). Run the command from the project root; the
requirements file alone is not a standalone download.

The core install is enough to start Studio. Optional features need additional
Python packages:

```powershell
python -m pip install -e ".[ml]"
python -m pip install -e ".[face]"
python -m pip install -e ".[index]"
python -m pip install -e ".[desktop]"
```

- `ml` installs the ML runtimes used by embedding and quality adapters.
- `face` installs face-analysis dependencies. Face analysis and identity
  matching are separate options and are off by default.
- `index` installs optional vector-index packages.
- `desktop` installs the experimental desktop shell.

For development and tests:

```powershell
python -m pip install -e ".[test]"
```

Model weights are separate from Python packages. PicPick does not download
weights automatically at startup. In **Assets & models**, downloadable
registry assets—including OpenCLIP, the aesthetic head, NIMA, MUSIQ, MediaPipe,
YuNet, and SFace—have per-model download controls and require your explicit
approval. Known registry SHA-256 values are checked automatically. If a
checksum is not registered, the download remains unavailable until you provide
a SHA-256 verified independently from a trusted source. License/commercial-use
status is separate and remains visible; downloading does not verify rights.
OpenCV Haar is bundled with the optional OpenCV dependency. MUSIQ can be
downloaded but has no validated runtime adapter and does not produce scores.

## Start PicPick

Start Studio without selecting a photo folder first:

```powershell
python -m picpick serve --port 8000
```

Open <http://127.0.0.1:8000> in your browser. From Studio, create or open a
project and choose a folder using the native **Browse** picker or enter its path.
The server binds to loopback; do not expose it to a LAN or the public internet.
Keep the terminal open while using PicPick and press `Ctrl+C` to stop it.

To open a project directly:

```powershell
python -m picpick serve "D:\Photos\Wedding-2026" --port 8000
```

Other useful commands:

```powershell
python -m picpick --help
python -m picpick open "D:\Photos\Wedding-2026"
```

## Workflow

### 1. Choose what to analyze

On the Processing page, select any combination of:

- **Organize moments** - prepare images and group related frames.
- **Face analysis** - detect faces for review. This does not enable face-quality
  analysis or identity matching.
- **Quality scores** - run available scoring models and refresh recommendations
  when moments exist.
- **All analysis** - organize moments, analyze faces, score available evidence,
  and curate recommendations.

You can run more processing later. Existing photo decisions are preserved.
Studio reports job progress, skipped files, and failures, and supports monitoring
and resuming project work.

### 2. Review moments and faces

Review all photos, one moment at a time, or filter by recommendations, decisions,
and score availability. Photo details show available component scores, missing
weighted evidence, and the moment recommendation role. Scores are ranking aids,
not probabilities.

Face detection, face quality, and identity matching are distinct settings.
Identity matching is opt-in. The anonymous face-group tools can calibrate
grouping, regroup by a similarity threshold, or bulk-regroup current groups.
Bulk regrouping uses saved face embeddings rather than rerunning detection;
preview the group count before applying it. These operations do not change
photo picks or feedback, and the previous grouping can be restored.

### 3. Curate

Curate provides two kinds of suggestions:

- A **moment primary** and score-ordered **alternatives** for eligible images
  within each moment.
- A diverse album-level selection using Maximum Marginal Relevance (MMR).

Only current eligible overall scores are used. If a positively weighted
component is missing, the overall score remains unavailable (`NULL`) and that
image cannot receive an automatic recommendation. Rerunning analysis or
curation does not create or overwrite your photo decisions.

### 4. Export

Export selected original files to the project output area using a hardlink or
copy, or export a filename list or CSV with paths. PicPick reports skipped files
and collisions; check the report before delivery. Proxies are not exported as
originals.

## Models and evidence

Models are used only for the roles listed below. A model's paper or code
repository is a citation, not proof that its specific checkpoint or training
data can be redistributed or used commercially. Check the asset status in
Studio before use.

| Model or component | PicPick use | Notes and citations |
|---|---|---|
| [OpenCLIP ViT-L/14](https://github.com/mlfoundations/open_clip) ([CLIP paper](https://arxiv.org/abs/2103.00020)) | Visual embeddings for similarity and organization | An embedding is not a photo-quality score. The installed checkpoint's rights and checksum may remain unverified. |
| [Improved Aesthetic Predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor) | Optional aesthetic estimate from a CLIP embedding | A provisional baseline, not a technical or wedding-portrait judgment. Checkpoint/data rights and commercial-use status remain unverified. |
| [NIMA](https://arxiv.org/abs/1709.05424) ([Idealo implementation](https://github.com/idealo/image-quality-assessment)) | Optional MobileNet technical-quality estimate | Integrated as a provisional technical component when its verified asset is available. It is not a calibrated wedding keeper score; checkpoint and dataset rights require separate review. |
| [OpenCV Haar cascades](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) | Optional face detection | Detection does not identify a person or determine whether a photo is good. |
| [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) | Optional face landmarks, expression/blink evidence, and coarse pose evidence | Not a standalone portrait-quality score. Gaze is unavailable; the model asset's verification and rights status must be checked. |
| [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Optional anonymous face grouping | Requires explicit identity opt-in. Groups are provisional and are not a guarantee of identity accuracy. |

**Not currently scoring:** MUSIQ is registered as a candidate, but PicPick does
not have a validated runtime adapter for it, so it contributes no score. See
the [MUSIQ paper](https://arxiv.org/abs/2108.05997) and
[Google Research implementation](https://github.com/google-research/google-research/tree/master/musiq).

Technical sharpness, exposure, and clipping measurements are diagnostics only;
they do not substitute for a model-based technical score. Missing evidence is
left unavailable rather than replaced with a guessed value. Review the
[scoring roadmap](./docs/SCORING_ROADMAP.md) for evaluation plans and current
limitations.

## Data, privacy, and project files

- Original photos are read-only. Project manifests and generated data are stored
  separately from source image bytes.
- The default project cache is `_picpick` inside the selected photo folder.
- Model weights are stored under `%LOCALAPPDATA%\PicPick\models` on Windows by
  default. Set `PICPICK_MODEL_ROOT` to use another shared model directory.
- Scanning, analysis, review, and export run locally. Network access is needed
  only for explicitly approved package or model downloads.
- The local API binds to `127.0.0.1`; state-changing requests reject
  non-loopback origins and hosts.

## Development

Run the test suite from the project root:

```powershell
python -m pytest
```

Tests use synthetic images and temporary project directories; they do not
require a photo library or network downloads. GPU inference and complete
clean-machine packaging are not certified.

Project documentation:

- [Architecture and decisions](./docs/ARCHITECTURE.md)
- [V2 specification](./docs/SPEC_V2.md)
- [Scoring roadmap](./docs/SCORING_ROADMAP.md)
- [Project progress](./docs/PROGRESS.md)

## Current limitations

- Scores and recommendations are provisional and have not been calibrated
  against studio preferences or a held-out set of weddings.
- The portrait component is not a validated wedding-specific judgment. Smile,
  eye state, and pose are evidence, not universal definitions of a good photo.
- MUSIQ does not currently produce scores.
- Face grouping can combine different people or split one person into multiple
  groups. Calibration samples and previews do not guarantee identity accuracy.
- JPEG and PNG are supported by the current scanner. RAW, HEIC, and video
  workflows are not implemented.
- GPU performance, CUDA configurations, model rights, and commercial use must
  be evaluated for the exact machine and assets; they are not guaranteed by the
  model citations above.

See [project progress](./docs/PROGRESS.md) for the latest implementation and
verification record.
