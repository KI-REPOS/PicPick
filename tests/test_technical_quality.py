from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from picpick.ai.quality import TechnicalQualityDiagnostics
from picpick.ai.quality.nima import NIMATechnicalAnalyzer
from picpick.ai.registry import get_model_manifest
from picpick.core.ingestion.scanner import LibraryScanner
from picpick.core.ranking.ranker import Ranker
from picpick.database.project_manifest import create_project_manifest


def test_technical_measurements_distinguish_blur_and_clipping(tmp_path: Path) -> None:
    sharp_path = tmp_path / "sharp.png"
    image = Image.new("RGB", (128, 128), (120, 120, 120))
    draw = ImageDraw.Draw(image)
    for x in range(0, 128, 16):
        draw.rectangle((x, 0, x + 7, 127), fill=(240, 240, 240))
    image.save(sharp_path)
    blurred_path = tmp_path / "blurred.png"
    image.filter(ImageFilter.GaussianBlur(radius=5)).save(blurred_path)
    white_path = tmp_path / "clipped.png"
    Image.new("RGB", (128, 128), (255, 255, 255)).save(white_path)

    analyzer = TechnicalQualityDiagnostics()
    sharp = analyzer.analyze(sharp_path)
    blurred = analyzer.analyze(blurred_path)
    clipped = analyzer.analyze(white_path)

    assert sharp["measurements"]["sharpness"] > blurred["measurements"]["sharpness"]
    assert clipped["measurements"]["clipping"] > sharp["measurements"]["clipping"]
    assert clipped["measurements"]["exposure"] < sharp["measurements"]["exposure"]
    assert "score" not in clipped
    assert clipped["evidence"]["calibration"] == "uncalibrated"
    assert clipped["measurements"]["noise"] is None
    assert clipped["measurements"]["motion_blur"] is None


def test_technical_measurements_report_unreadable_input(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not an image")

    result = TechnicalQualityDiagnostics().analyze(corrupt_path)

    assert result["measurements"]["sharpness"] is None
    assert result["flags"] == ["technical_image_unreadable"]
    assert "unavailable_reason" in result["evidence"]


def test_scoring_revision_masks_old_technical_values(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (64, 64), (120, 120, 120)).save(root / "sample.png")
    manifest = create_project_manifest(root)
    db_path = manifest.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, manifest.id)
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    Ranker(str(db_path)).score(
        [image_id],
        signals_by_image={
            image_id: {
                "technical": 0.8,
                "aesthetic": 0.7,
                "model_evidence": {
                    "technical": {
                        "registry_id": "test-technical-model",
                        "checksum_verification": "human_confirmed",
                    }
                },
            }
        },
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """UPDATE image_scores SET explanation_json=?
               WHERE image_id=? AND score_type='technical'""",
            (json.dumps({"scoring_revision": 2}), image_id),
        )
        conn.commit()

    saved = Ranker(str(db_path)).repository.get_saved_scoring_signals(
        [image_id], "general"
    )

    assert "technical" not in saved.get(image_id, {})


def test_nima_manifest_records_observed_checksum_without_license_claim() -> None:
    manifest = get_model_manifest("nima_mobilenet_technical")

    assert manifest["checksum_sha256"] == (
        "78c8bb95098fd27695de4147465f4fd504d0ca5e11699a487534854b5aeb3036"
    )
    assert manifest["license_id"] is None
    assert manifest["license_url"] is None
    assert manifest["commercial_use_status"] == "unverified"
    assert manifest["install_state"] == "downloaded_verified"


def test_registry_observed_technical_evidence_is_currently_eligible(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (64, 64), (120, 120, 120)).save(root / "sample.png")
    project = create_project_manifest(root)
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    output = Ranker(str(db_path)).score(
        [image_id],
        signals_by_image={
            image_id: {
                "technical": 0.65,
                "aesthetic": 0.7,
                "subject_visibility": 0.6,
                "face_agg": 0.6,
                "faces_present": 1.0,
                "eyes_open": 0.9,
                "model_evidence": {
                    "technical": {
                        "registry_id": "nima_mobilenet_technical",
                        "checksum_verification": "registry_observed",
                    }
                },
            }
        },
    )

    overall = next(row for row in output if row["score_type"] == "overall")
    assert overall["score"] is not None
    assert overall["explanation"]["ranking_eligible"] is True
