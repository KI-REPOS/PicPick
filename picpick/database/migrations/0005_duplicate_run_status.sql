CREATE TABLE duplicate_runs (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  job_id TEXT,
  status TEXT NOT NULL CHECK (status IN ('running','succeeded','partial','failed')),
  image_count INTEGER NOT NULL,
  exact_status TEXT NOT NULL CHECK (exact_status IN ('not_run','running','succeeded','partial','failed')),
  exact_group_count INTEGER NOT NULL DEFAULT 0,
  exact_errors_json TEXT NOT NULL DEFAULT '[]',
  near_status TEXT NOT NULL CHECK (near_status IN ('not_run','running','succeeded','partial','failed')),
  near_group_count INTEGER NOT NULL DEFAULT 0,
  near_errors_json TEXT NOT NULL DEFAULT '[]',
  error_text TEXT,
  started_at TEXT NOT NULL,
  completed_at TEXT
);

CREATE INDEX idx_duplicate_runs_project_started
ON duplicate_runs(project_id, started_at DESC);
