CREATE TABLE face_identity_pair_reviews (
  id INTEGER PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  left_face_id INTEGER NOT NULL,
  right_face_id INTEGER NOT NULL,
  left_image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  right_image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  left_bbox_json TEXT NOT NULL,
  right_bbox_json TEXT NOT NULL,
  similarity REAL NOT NULL,
  sample_stratum TEXT NOT NULL CHECK (sample_stratum IN ('same_photo', 'lower', 'middle', 'upper')),
  model_id TEXT NOT NULL,
  preprocessing_version TEXT NOT NULL,
  label TEXT CHECK (label IS NULL OR label IN ('same', 'different')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  CHECK (left_face_id < right_face_id),
  UNIQUE (project_id, left_face_id, right_face_id, model_id, preprocessing_version)
);

CREATE INDEX idx_face_identity_pair_reviews_project
  ON face_identity_pair_reviews(project_id, id);
