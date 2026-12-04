---
description: "PicPick Slice 3: duplicates, embeddings fix, events/moments, MMR album"
agent: agent
---
Only start if Slices 1-2 are complete. Read ARCHITECTURE sections 6, 7, 14 and SPEC_V2 sections 14, 16.

1. Exact duplicates (tiered hash: size -> head/tail partial -> full on collision) and near duplicates (pHash and/or embedding distance) as separate `image_groups` relation types.
2. Aspect-preserving CLIP preprocessing as a NEW versioned preprocessing (`preprocessing_version` differs; keep the V1 squash version available). Keep both embeddings distinct.
3. FAISS (optional extra) index built from SQLite embeddings; rebuildable; CPU fallback with numpy when FAISS is absent.
4. Event/session grouping (configurable gap, default multi-hour) separate from moment/burst grouping (12s default); manual edits set `user_locked` and are never overwritten.
5. Component scores (technical, aesthetic, subject, overall) with confidence and profile weights; keep `legacy` profile reproducible; every score has an explanation.
6. MMR album curation honoring target count, locked picks, chronology and one-per-moment diversity; selection reasons stored in `album_images.selection_reason_json`.
7. Evaluation harness skeleton (pairwise F1 for clustering, redundancy metric for albums) runnable on a labelled folder; do not claim benchmark results.

Tests with synthetic data for each. Update `docs/PROGRESS.md`.
