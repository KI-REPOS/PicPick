---
description: "PicPick Slice 2: model registry, face switches, V1->V2 migration"
agent: agent
---
Only start if Slice 1 is complete in `docs/PROGRESS.md`. Read ARCHITECTURE sections 2, 3, 14 and SPEC_V2 sections 10, 12.

1. **Model registry**: JSON manifests for OpenCLIP ViT-L/14, aesthetic head, InsightFace buffalo_l, MediaPipe face landmarker (purpose, version, size, runtime, source URL, checksum_sha256 = null until verified, license fields = null/`unverified`, install policy bundled|on_demand|optional). `ensure_installed(model_id, user_approved)` downloads only with approval, verifies SHA-256 (refuse if checksum null AND policy requires verification; surface a clear error), supports cancel/remove/reinstall. No model loads without a manifest. Never invent checksums or license ids.
2. **Face switches** in project settings: detection / quality / identity, all off by default; identity code path unreachable unless opted in; delete/reset of face-derived records.
3. **Backup/restore utility** (M0) producing a baseline JSON (counts, picks, clusters, DB hash, cache inventory) and a tested restore.
4. **V1 -> V2 migration** (M1-M4 of SPEC section 12) from `<cache>/wedpick.db`: preserve legacy ids; `user_pick` -> `current_decisions` + `user_feedback` (NULL stays undecided, 0 reject, 1 pick); `auto_pick` -> `recommendations`; clusters -> moments tagged `legacy_12s_clip` + `legacy_cluster_map`; `ts` -> `captured_at` with source `legacy_local`; faces JSON -> `faces` rows; `emb` blob validated (dimension x 2 bytes for float16); proxies/thumbs -> derivatives. Never modify the legacy DB. Implement all validation checks from SPEC 12.4 as a report; **any `user_pick` mismatch fails the migration**.

Tests: generate a legacy DB with a script and migrate it; assert exact pick preservation, count/ID/path reconciliation, blob validation, face box range [0,1], rollback path. Update `docs/PROGRESS.md`.
