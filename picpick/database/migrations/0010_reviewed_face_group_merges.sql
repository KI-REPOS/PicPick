CREATE TABLE face_identity_group_merge_backups (
  project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL,
  preprocessing_version TEXT NOT NULL,
  grouping_was_present INTEGER NOT NULL CHECK (grouping_was_present IN (0, 1)),
  grouping_json TEXT,
  groups_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE face_identity_group_merge_overrides (
  id INTEGER PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL,
  preprocessing_version TEXT NOT NULL,
  face_ids_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX idx_face_identity_group_merge_overrides_project
  ON face_identity_group_merge_overrides(project_id, model_id, preprocessing_version);

CREATE TABLE face_identity_group_merge_reviews (
  id INTEGER PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL,
  preprocessing_version TEXT NOT NULL,
  left_group_signature TEXT NOT NULL,
  right_group_signature TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('merge', 'separate')),
  similarity REAL NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(
    project_id, model_id, preprocessing_version,
    left_group_signature, right_group_signature
  )
);
