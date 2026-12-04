ALTER TABLE images
ADD COLUMN proxy_strategy_reason TEXT NOT NULL DEFAULT 'legacy_strategy';

ALTER TABLE image_derivatives
ADD COLUMN quality INTEGER
CHECK (quality IS NULL OR quality BETWEEN 1 AND 100);

UPDATE images
SET proxy_strategy_reason = CASE
    WHEN proxy_strategy='generate_proxy' AND MAX(COALESCE(width, 0), COALESCE(height, 0)) > 2560
        THEN 'long_side_exceeds_2560_px'
    WHEN proxy_strategy='generate_proxy' AND COALESCE(orientation, 1) != 1
        THEN 'orientation_requires_normalization'
    WHEN proxy_strategy='generate_proxy' THEN 'legacy_folder_profile_requires_proxy'
    WHEN proxy_strategy='use_as_is' THEN 'legacy_within_as_is_limits'
    ELSE 'legacy_strategy'
END;

UPDATE image_derivatives
SET relative_path = CASE derivative_type
        WHEN 'proxy' THEN 'derivatives/' || printf('%05d', image_id) || '.jpg'
        WHEN 'thumb' THEN 'thumbs/' || printf('%05d', image_id) || '.jpg'
    END,
    quality = CASE derivative_type
        WHEN 'proxy' THEN 88
        WHEN 'thumb' THEN 80
    END
WHERE preprocessing_version='v1-2048-384';
