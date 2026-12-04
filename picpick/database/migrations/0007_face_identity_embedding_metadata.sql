ALTER TABLE faces ADD COLUMN embedding_dimension INTEGER;
ALTER TABLE faces ADD COLUMN embedding_dtype TEXT;
ALTER TABLE faces ADD COLUMN embedding_preprocessing_version TEXT;

CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id, id);
CREATE INDEX IF NOT EXISTS idx_face_people_person_id ON face_people(person_id, face_id);
CREATE INDEX IF NOT EXISTS idx_people_project_id ON people(project_id, id);
