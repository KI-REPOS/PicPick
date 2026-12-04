CREATE TABLE event_images (
  event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  position INTEGER NOT NULL DEFAULT 0,
  membership_source TEXT NOT NULL DEFAULT 'model',
  user_locked INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(event_id, image_id)
);

CREATE INDEX idx_event_images_image ON event_images(image_id);