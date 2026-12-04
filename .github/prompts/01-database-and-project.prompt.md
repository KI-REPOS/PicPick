---
description: "PicPick Slice 1a: migrations, connection/writer, project manifest"
agent: agent
---
Read `.github/copilot-instructions.md`, `docs/ARCHITECTURE.md` (sections 2, 3, 5, 14) and `docs/schema_v2_proposed.sql`.

Implement:
1. `picpick/database/migrations/0001_initial.sql` = the proposed schema (copy as-is; it already includes the documented fixes).
2. Migration runner: numbered `.sql` files, each applied in one transaction, recorded in `schema_migrations`, idempotent, refuses to run if the DB version is newer than the code.
3. Connection factory (WAL, foreign_keys ON, busy_timeout) and a **single writer thread** with a queue: `submit(callable) -> Future`. Reads use separate connections.
4. Project manifest `picpick.project.json` create/open/validate (project id UUID, root, cache path default `<root>/_picpick`, schema version, settings). Opening a project runs migrations and ensures exactly one `projects` row. No hard-coded paths.
5. Repositories (in `picpick/database/repositories/`) for projects and images (upsert, get, list by state). Return dataclasses.

Tests: fresh DB migrates; running twice is a no-op; newer-version DB is refused; manifest round-trips; writer serializes concurrent submits; foreign keys enforced. Run `pytest`, fix failures, update `docs/PROGRESS.md`.
