---
description: "PicPick Slice 1b: incremental scanner, folder probing, decoder adapter"
agent: agent
---
Read `.github/copilot-instructions.md`, `docs/ARCHITECTURE.md` (sections 4, 6) and the `stage_scan` / `_exif_ts` code in `legacy/wedpick.py`.

Implement in `picpick/core/ingestion`, `metadata`, `probing`:
1. **Decoder adapter** interface + Pillow implementation for JPEG and PNG (header-only `probe(path)` returning width, height, format, mode, orientation, quant-table presence; full `decode`). Extension AND signature check. Decompression-bomb guard. HEIC/RAW are NOT implemented now; unknown formats go to `skipped_files` with reason `unsupported_format`.
2. **Incremental scanner** (`LibraryScanner` per SPEC section 8): walk the root skipping `_picpick` and `_wedpick`; classify every file as new / changed (size or mtime_ns differs) / missing / unchanged; update `images.file_state`; mark changed images' derivatives stale; **never touch decisions**; corrupt/unsupported files -> `skipped_files`. Return a `ScanSummary`. Keep stable image ids for unchanged paths.
3. **Metadata reader:** EXIF DateTimeOriginal (+SubSecTime), camera make/model, orientation; `captured_at_source` = exif | mtime | unknown. Preserve V1 behaviour (EXIF first, mtime fallback).
4. **Folder prober:** per top-level sub-folder, sample up to ~12 files (first, last, a few random with a fixed seed), cap ~60 total, header-only reads. Produce `folder_profiles` rows with the strategy rules in ARCHITECTURE section 6 and warnings (low EXIF-time ratio, tiny mtime spread, low-res). User override column respected.
5. Per-image guard function `strategy_for(image, folder_profile)` that enforces the strategy on every image.

Tests with synthetic fixtures: new/changed/missing/unchanged detection, a modified file re-flags only that image, corrupt file reported, mixed-resolution folders get different strategies, a stray large file in an as-is folder still gets `generate_proxy`, decisions untouched by rescan. Run `pytest`, update `docs/PROGRESS.md`.
