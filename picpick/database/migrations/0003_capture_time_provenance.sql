ALTER TABLE images
ADD COLUMN captured_at_timezone_known INTEGER NOT NULL DEFAULT 0
CHECK (captured_at_timezone_known IN (0, 1));

UPDATE images
SET captured_at_source='legacy_local',
    captured_at_timezone_known=0
WHERE captured_at_source='exif';

UPDATE images
SET captured_at_timezone_known=1
WHERE captured_at_source='mtime';
