-- PicPick V2 proposed schema (migration 0001 starting point).
-- Derived from docs/SPEC_V2.md section 6 with these deliberate corrections:
--   [FIX1] moments.project_id added (spec only linked moments via a nullable event_id)
--   [FIX2] current_decisions added: fast "latest decision" table; user_feedback stays the append-only log.
--          No row = undecided (preserves legacy user_pick NULL vs 0 vs 1).
--   [FIX3] image_scores has a uniqueness key so reruns replace instead of piling up.
--   [FIX4] legacy_cluster_map records legacy cluster id -> moment id.
--   [NEW]  folder_profiles (probe results per source folder), skipped_files (unsupported/corrupt report),
--          images.source_kind / proxy_strategy, derivative 'asis' support, schema for decision explanations.
-- Conventions: UTC ISO-8601 TEXT for created_at/updated_at; captured_at is REAL unix seconds.
-- One SQLite DB per project; the projects table holds exactly one row.
PRAGMA foreign_keys = ON;

CREATE TABLE schema_migrations (
  version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, description TEXT NOT NULL
);

CREATE TABLE projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, root_path TEXT NOT NULL,
  cache_path TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  settings_json TEXT NOT NULL DEFAULT '{}', schema_version INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'active'
);

-- Probe result per top-level source folder (camera/phone/export). Drives proxy strategy.
CREATE TABLE folder_profiles (
  id INTEGER PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  folder_rel TEXT NOT NULL,
  sampled_count INTEGER NOT NULL,
  median_long_side INTEGER, formats_json TEXT NOT NULL DEFAULT '{}',
  has_exif_time_ratio REAL, mtime_spread_seconds REAL,
  detected_strategy TEXT NOT NULL CHECK (detected_strategy IN ('use_as_is','generate_proxy')),
  user_override TEXT CHECK (user_override IN ('use_as_is','generate_proxy')),
  warnings_json TEXT NOT NULL DEFAULT '[]', probed_at TEXT NOT NULL,
  UNIQUE(project_id, folder_rel)
);

CREATE TABLE images (
  id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  canonical_path TEXT NOT NULL, relative_path TEXT NOT NULL, file_name TEXT NOT NULL,
  folder_rel TEXT NOT NULL DEFAULT '',
  extension TEXT NOT NULL, file_size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
  content_sha256 TEXT, perceptual_hash TEXT, width INTEGER, height INTEGER,
  captured_at REAL, captured_at_source TEXT
    CHECK (captured_at_source IN ('exif','mtime','filename_order','legacy_local','unknown')),
  camera_make TEXT, camera_model TEXT, orientation INTEGER,
  source_kind TEXT NOT NULL DEFAULT 'unknown'
    CHECK (source_kind IN ('original','existing_proxy','unknown')),
  proxy_strategy TEXT CHECK (proxy_strategy IN ('use_as_is','generate_proxy')),
  first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
  file_state TEXT NOT NULL DEFAULT 'present'
    CHECK (file_state IN ('present','changed','missing')),
  UNIQUE(project_id, canonical_path)
);
CREATE INDEX idx_images_capture ON images(project_id, captured_at);
CREATE INDEX idx_images_hash ON images(project_id, content_sha256);
CREATE INDEX idx_images_state ON images(project_id, file_state);

CREATE TABLE skipped_files (
  id INTEGER PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  canonical_path TEXT NOT NULL, reason TEXT NOT NULL, detail TEXT, seen_at TEXT NOT NULL,
  UNIQUE(project_id, canonical_path)
);

-- 'asis' derivatives point at the original file (is_original=1); nothing is copied.
CREATE TABLE image_derivatives (
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  derivative_type TEXT NOT NULL CHECK (derivative_type IN ('proxy','thumb')),
  relative_path TEXT NOT NULL, is_original INTEGER NOT NULL DEFAULT 0,
  width INTEGER, height INTEGER, format TEXT,
  source_fingerprint TEXT NOT NULL, preprocessing_version TEXT NOT NULL, created_at TEXT NOT NULL,
  UNIQUE(image_id, derivative_type, source_fingerprint, preprocessing_version)
);

CREATE TABLE model_registry (
  id TEXT PRIMARY KEY, display_name TEXT NOT NULL, version TEXT NOT NULL,
  model_kind TEXT NOT NULL, source_uri TEXT, local_path TEXT, checksum_sha256 TEXT,
  license_id TEXT, license_url TEXT, commercial_use_status TEXT NOT NULL DEFAULT 'unverified',
  install_policy TEXT NOT NULL, install_state TEXT NOT NULL DEFAULT 'not_installed',
  runtime TEXT, device_requirements_json TEXT NOT NULL DEFAULT '{}',
  input_spec_json TEXT NOT NULL DEFAULT '{}', output_spec_json TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE TABLE model_runs (
  id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL REFERENCES model_registry(id), model_version TEXT NOT NULL,
  preprocessing_version TEXT NOT NULL, started_at TEXT NOT NULL, completed_at TEXT,
  status TEXT NOT NULL, device TEXT, config_json TEXT NOT NULL DEFAULT '{}', error_text TEXT
);

CREATE TABLE image_embeddings (
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL REFERENCES model_registry(id), model_version TEXT NOT NULL,
  preprocessing_version TEXT NOT NULL, dimension INTEGER NOT NULL,
  dtype TEXT NOT NULL, vector BLOB NOT NULL, normalized INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  UNIQUE(image_id, model_id, model_version, preprocessing_version)
);
CREATE INDEX idx_embedding_model ON image_embeddings(model_id, model_version);

CREATE TABLE image_scores (
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  model_run_id INTEGER REFERENCES model_runs(id), profile_id TEXT NOT NULL DEFAULT 'general',
  score_type TEXT NOT NULL, score REAL, confidence REAL,
  scope_type TEXT NOT NULL DEFAULT 'moment', scope_id INTEGER,
  rank_in_scope INTEGER, scope_size INTEGER,
  components_json TEXT NOT NULL DEFAULT '{}', flags_json TEXT NOT NULL DEFAULT '[]',
  explanation_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  UNIQUE(image_id, profile_id, score_type, scope_type, scope_id)
);

CREATE TABLE events (
  id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  title TEXT, start_at REAL, end_at REAL, grouping_method TEXT NOT NULL,
  confidence REAL, user_locked INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);

CREATE TABLE moments (
  id INTEGER PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  event_id INTEGER REFERENCES events(id) ON DELETE SET NULL,
  title TEXT, start_at REAL, end_at REAL, grouping_method TEXT NOT NULL,
  confidence REAL, user_locked INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE INDEX idx_moments_project ON moments(project_id, start_at);

CREATE TABLE moment_images (
  moment_id INTEGER NOT NULL REFERENCES moments(id) ON DELETE CASCADE,
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  position INTEGER NOT NULL DEFAULT 0, membership_source TEXT NOT NULL DEFAULT 'model',
  PRIMARY KEY(moment_id, image_id)
);

CREATE TABLE legacy_cluster_map (
  legacy_cluster_id INTEGER PRIMARY KEY,
  moment_id INTEGER NOT NULL REFERENCES moments(id) ON DELETE CASCADE
);

CREATE TABLE image_groups (
  id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  relation_type TEXT NOT NULL CHECK (relation_type IN ('exact_duplicate','near_duplicate','same_moment','similar')),
  created_by TEXT NOT NULL, confidence REAL, created_at TEXT NOT NULL
);

CREATE TABLE image_group_members (
  group_id INTEGER NOT NULL REFERENCES image_groups(id) ON DELETE CASCADE,
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  PRIMARY KEY(group_id, image_id)
);

CREATE TABLE faces (
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  detector_model_id TEXT REFERENCES model_registry(id), bbox_json TEXT NOT NULL,
  face_size_px REAL, detection_confidence REAL, quality_json TEXT NOT NULL DEFAULT '{}',
  embedding_model_id TEXT REFERENCES model_registry(id), embedding BLOB, created_at TEXT NOT NULL
);

CREATE TABLE people (
  id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  display_name TEXT, user_confirmed INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE TABLE face_people (
  face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  assignment_source TEXT NOT NULL, confidence REAL, user_confirmed INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(face_id, person_id)
);

CREATE TABLE user_feedback (
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  feedback_type TEXT NOT NULL, value_json TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'user',
  created_at TEXT NOT NULL
);

CREATE TABLE current_decisions (
  image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
  decision TEXT NOT NULL CHECK (decision IN ('pick','reject')),
  source TEXT NOT NULL DEFAULT 'user', updated_at TEXT NOT NULL
);

CREATE TABLE recommendations (
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  profile_id TEXT NOT NULL DEFAULT 'general', recommended INTEGER NOT NULL,
  reason_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL,
  PRIMARY KEY(image_id, profile_id)
);

CREATE TABLE albums (
  id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  title TEXT NOT NULL, profile_id TEXT NOT NULL DEFAULT 'general',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE TABLE album_images (
  album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  position INTEGER NOT NULL, selection_reason_json TEXT NOT NULL DEFAULT '{}',
  user_locked INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(album_id, image_id)
);

CREATE TABLE jobs (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  job_type TEXT NOT NULL, target_type TEXT, target_id TEXT,
  status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed','cancelled','paused')),
  priority INTEGER NOT NULL DEFAULT 0, attempt_count INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 2, progress_current INTEGER NOT NULL DEFAULT 0,
  progress_total INTEGER, skipped_count INTEGER NOT NULL DEFAULT 0, failed_count INTEGER NOT NULL DEFAULT 0,
  started_at TEXT, completed_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  error_text TEXT, idempotency_key TEXT, metadata_json TEXT NOT NULL DEFAULT '{}'
);

-- end of initial schema
