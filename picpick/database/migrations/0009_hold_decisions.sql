CREATE TABLE current_decisions_replacement (
  image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
  decision TEXT NOT NULL CHECK (decision IN ('pick','reject','hold')),
  source TEXT NOT NULL DEFAULT 'user',
  updated_at TEXT NOT NULL
);

INSERT INTO current_decisions_replacement(image_id, decision, source, updated_at)
SELECT image_id, decision, source, updated_at FROM current_decisions;

DROP TABLE current_decisions;
ALTER TABLE current_decisions_replacement RENAME TO current_decisions;
