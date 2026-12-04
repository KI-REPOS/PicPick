---
description: "PicPick Slice 4: progress UI, SSE, v2 API, desktop launcher"
agent: agent
---
Only start if Slices 1-3 are complete. Read ARCHITECTURE sections 9, 11 and SPEC_V2 section 11.

1. SSE endpoint `/api/v2/projects/{id}/events` + polling fallback, fed from the `jobs` table.
2. Processing panel in the browser UI (keep old keyboard/review features working): pipeline bar with done/total/skipped/failed, throughput, elapsed/ETA, device + RAM/VRAM + profile, probe summary per folder (with override control), running totals, recent-thumbnail strip, error list with per-file retry, pause/cancel.
3. Per-image "Why" drawer: score, rank in moment, per-term contribution bars, flags with evidence, comparison to best frame, decision source. Text generated from `explanation_json` by templates (no LLM).
4. "Open project" screen (path input + recent projects), export screen with the three output modes and report view.
5. Desktop launcher behind an interface: start/stop local service, open project, open browser. Spike `pywebview`; document packaging/licensing findings instead of guessing.

Update `docs/PROGRESS.md`.
