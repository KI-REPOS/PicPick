# Database migrations

Add numbered SQL migration files here, such as `0001_initial_schema.sql`.

`0007_face_identity_embedding_metadata.sql` adds the dimension, dtype, and preprocessing version required to validate face-embedding blobs and indexes for identity group lookups.

`0008_face_identity_pair_reviews.sql` stores local same/different face-pair calibration labels separately from photo decisions and feedback. Labels are removed when anonymous face identity is switched off.

`0009_hold_decisions.sql` adds an explicit persisted `hold` decision while preserving existing picks and rejects. No decision row continues to mean undecided.

`0010_reviewed_face_group_merges.sql` stores approved face-group merge overrides, reviewed merge/separate group-pair decisions, and a one-level snapshot of the prior model grouping so users can restore it. This state is separate from photo decisions and feedback.
