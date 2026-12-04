CREATE TABLE moment_review_labels (
  image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
  moment_id INTEGER NOT NULL,
  label TEXT NOT NULL CHECK (label IN ('primary', 'alternative')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX idx_moment_review_labels_primary
  ON moment_review_labels(moment_id)
  WHERE label='primary';

CREATE INDEX idx_moment_review_labels_moment
  ON moment_review_labels(moment_id);
