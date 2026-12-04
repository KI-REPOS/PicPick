---
description: "PicPick Slice 1e: compatibility API + security, serve legacy UI"
agent: agent
---
Read `.github/copilot-instructions.md`, `docs/ARCHITECTURE.md` sections 8 and 11, and `stage_serve` in `legacy/wedpick.py` plus `legacy/index.html`.

Implement `picpick/api` and `picpick/app`:
1. FastAPI app factory bound to 127.0.0.1. Middleware rejecting state-changing requests (POST/PUT/DELETE) whose `Origin` or `Host` is not loopback.
2. **Compatibility routes** with response shapes IDENTICAL to V1 so `legacy/index.html` works unmodified: `GET /` (serve a copy at `picpick/web_review/index.html`, identical to legacy), `GET /api/clusters`, `GET /api/faces/{id}`, `GET /img/{kind}/{id}` (thumb|proxy|full; `full` serves the original; as-is derivatives serve the original), `POST /api/pick`, `POST /api/export`.
3. `/api/pick`: v=1 -> pick, v=0 -> reject, v=null -> clear; writes `current_decisions` + appends `user_feedback` atomically via the writer. The `u` field in `/api/clusters` is null/0/1 derived from `current_decisions`; `a` from `recommendations`.
4. **Export service** (`core/export`): effective pick = user decision, else recommendation. Modes hardlink/copy of ORIGINALS keeping names; never skip or overwrite silently; collision -> short suffix and recorded; hardlink failure -> copy and recorded; return and write a report (CSV + JSON manifest with id, original path, relative path, file name, score, decision source, reason). `POST /api/export` returns the V1 keys (`exported`, `hardlinked`, `folder`) plus `skipped`, `collisions`, `report`.
5. Minimal `GET /api/v2/projects/{id}/status` and `GET /api/v2/jobs/{job_id}`.

Tests (FastAPI `TestClient`): response-shape tests against V1 shapes, pick/clear round-trip, rerun of scoring does not change decisions, cross-origin POST rejected, export collision handling and report, `full` serves original bytes. Run `pytest`, update `docs/PROGRESS.md`. Then tell me exactly how to run it on my Windows machine against a real folder.
