---
description: "PicPick Slice 1d: persistent job queue, stage adapters, CLI"
agent: agent
---
Read `.github/copilot-instructions.md`, `docs/ARCHITECTURE.md` (sections 7, 9, 12) and SPEC_V2 section 9 plus the whole of `legacy/wedpick.py`.

Implement:
1. **Persistent job queue** in `picpick/workers`: jobs persisted before execution; statuses queued/running/succeeded/failed/cancelled/paused; progress current/total/skipped/failed; max 2 attempts; cancellation checked at batch boundaries; **restart recovery** (jobs left `running` return to `queued`); idempotency key = stage + input fingerprint + model/version + preprocessing version + config; do not rerun a stage whose inputs are unchanged.
2. **Stage handlers** (thin adapters over core services): `scan`, `probe`, `preprocess`, `cluster`, `score`. For `embed` and `analyze` write the handler + a `Protocol` + a FAKE implementation for tests, and a real implementation ported from V1 under `picpick/ai/` with lazy heavy imports. Mark the real ones "UNVERIFIED (needs GPU run)".
3. **Legacy clustering** ported unchanged (12s chains per source folder + CLIP distance + time penalty, agglomerative, `SIM_DIST=0.14`) writing moments with `grouping_method='legacy_12s_clip'` and `moment_images`.
4. **Legacy scoring profile** `legacy`: port `photo_terms` and `stage_score` UNCHANGED, but (a) aesthetic NULL drops its term instead of using 0, (b) additionally persist the per-term contribution breakdown, flags with evidence and an `explanation_json` (ARCHITECTURE section 7), (c) write `image_scores` and `recommendations` (never touch decisions).
5. **CLI** (`picpick`): `open`, `scan`, `probe`, `run`, `stage <name>`, `status`, `serve`. CLI and API must call the same services.

Tests: golden tests for clustering and scoring using fixed synthetic embeddings/faces (assert identical ordering to V1 logic on the same inputs), NULL-aesthetic behaviour, explanation terms sum to the score, job restart recovery, cancellation, idempotent skip, decisions untouched. Run `pytest`, update `docs/PROGRESS.md`.
