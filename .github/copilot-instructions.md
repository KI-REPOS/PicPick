# PicPick — Copilot instructions (always on)

PicPick is a local-first Python photo culling/curation app evolving from a V1 script. Read `docs/ARCHITECTURE.md` (decisions win) and `docs/SPEC_V2.md` before non-trivial work. Track work in `docs/PROGRESS.md`.

## Hard rules
1. **Never modify, move, rename or delete original photos.** Read-only access to the library root.
2. **User decisions are sacred.** Model/stage reruns must never write to `current_decisions` or `user_feedback`.
3. **Unavailable score = NULL, never 0.**
4. **No SQL outside `picpick/database/`.** Route handlers and CLI contain no business logic; both call services.
5. **SQLite writes go through the single writer.** Workers return results; they do not write.
6. **Schema changes only via numbered SQL migrations** in `picpick/database/migrations/`, transactional, never edit an applied migration. Start from `docs/schema_v2_proposed.sql`.
7. **Keep concepts separate:** event, moment, burst, exact-duplicate, near-duplicate.
8. **Face detection / face quality / identity are separate switches, all off by default.** No identity code path runs without explicit opt-in.
9. **No model is loaded without a registry manifest entry.** Never invent checksums or license data — leave `null` and mark `unverified`.
10. **API binds 127.0.0.1 and rejects non-loopback Origin/Host on state-changing routes.**
11. **No silent failures.** Unsupported/corrupt files -> `skipped_files`. Export collisions/failures -> report.
12. `legacy/` is reference only. Never import from it in `picpick/`. Never edit it. Port behavior, then lock it with tests.

## Conventions
Python 3.11+, type hints, `pathlib.Path`, dataclasses/pydantic for DTOs, `logging` (no `print` outside CLI output), no face embeddings in logs. UTC ISO-8601 text timestamps; `captured_at` is unix seconds REAL with a `captured_at_source`. Unicode-safe file I/O on Windows (use `np.fromfile` + `cv2.imdecode`, not `cv2.imread`). Small focused modules; pure functions where possible so they are unit-testable without a GPU.

## Working style
Wrap existing V1 behavior first, prove equivalence with tests, then improve. Do not add AI models or algorithms not in the current slice. Write tests with the code. Run `pytest` before declaring a task done. If a requirement is ambiguous or conflicts with the docs, ask instead of guessing. State which parts you could not verify (e.g. GPU code).
