---
description: "PicPick Slice 1c: proxy/thumb generation or as-is derivatives"
agent: agent
---
Read `.github/copilot-instructions.md`, `docs/ARCHITECTURE.md` section 6, and `_proxy_job` / `stage_proxy` in `legacy/wedpick.py`.

Implement `picpick/core/preprocessing` (`DerivativeBuilder`):
- `generate_proxy`: EXIF-orientation-corrected 2048px long-side proxy (quality 88, bicubic) and 384px thumbnail (quality 80), exactly like V1, using Pillow `draft()` for JPEG speed. Multi-process pool, bounded workers, per-file failures recorded not fatal.
- `use_as_is`: create the derivative row with `is_original=1` pointing at the original; copy nothing; still generate the 384px thumbnail for the UI.
- Cache file names use the image id (`{id:05d}.jpg`) but all UI/reports must use the original name from `images`.
- Derivative rows carry `source_fingerprint` (size+mtime_ns) and `preprocessing_version` (constant `"v1-2048-384"`). Skip when an up-to-date row and file exist; rebuild when the source changed.
- Never write to the originals directory.

Tests: orientation is baked into pixels, sizes are correct, as-is produces no proxy file, changed source rebuilds, unchanged source is skipped, original bytes hash identical before/after. Run `pytest`, update `docs/PROGRESS.md`.
