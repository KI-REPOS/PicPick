---
applyTo: "picpick/database/**,tests/**/test_*migrat*.py,tests/**/test_repo*.py"
---
- Migrations are numbered `NNNN_description.sql`, applied in one transaction each, recorded in `schema_migrations`. Never edit an applied migration; add a new one.
- Connection: WAL, `foreign_keys=ON`, `busy_timeout` set. All writes funnel through the writer thread.
- Repositories return plain dataclasses/dicts, take explicit transactions for multi-step writes, use parameterized SQL only.
- `current_decisions`: no row = undecided. Writing a decision also appends to `user_feedback` in the same transaction.
- Embedding blobs store dimension + dtype + model + preprocessing version; validate `len(blob) == dimension * itemsize` on read.
