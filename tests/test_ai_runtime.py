from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from picpick.ai.embeddings import OpenCLIPEmbeddingModel
from picpick.ai.quality import AestheticQualityAnalyzer


def _install_mock_openclip(monkeypatch, tmp_path):
    class FakeTensor:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def to(self, device):
            return self

        def float(self):
            return self

        def squeeze(self, axis):
            return self

        def cpu(self):
            return self

        def unsqueeze(self, axis):
            return self

        @property
        def shape(self):
            return self.values.shape

        def numpy(self):
            return self.values

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def encode_image(self, tensor):
            return FakeTensor([[1.0, 2.0, 3.0]])

    def fake_preprocess(image):
        return FakeTensor(np.ones((3, 224, 224), dtype=np.float32))

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        no_grad=contextlib.contextmanager(lambda: (yield)),
        from_numpy=lambda values: FakeTensor(values),
        stack=lambda tensors: FakeTensor(np.stack([tensor.values for tensor in tensors])),
    )
    fake_open_clip = types.SimpleNamespace(
        get_pretrained_cfg=lambda *args: {"hf_hub": "test/model/"},
        create_model_and_transforms=lambda *args, **kwargs: (FakeModel(), None, fake_preprocess),
    )
    checkpoint = tmp_path / "cached-model.safetensors"
    checkpoint.write_bytes(b"mock")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(try_to_load_from_cache=lambda *args, **kwargs: str(checkpoint)),
    )


def test_openclip_embedding_runtime_uses_registry_and_model_factory(monkeypatch, tmp_path):
    _install_mock_openclip(monkeypatch, tmp_path)
    image_path = tmp_path / "model_image.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(image_path)

    model = OpenCLIPEmbeddingModel(model_name="ViT-L-14")
    vector = model.embed(image_path)

    assert len(vector) == 3
    assert np.isfinite(vector).all()
    assert vector[0] > 0.0


def test_openclip_runtime_prefers_shared_checkpoint(monkeypatch, tmp_path):
    _install_mock_openclip(monkeypatch, tmp_path)
    shared_root = tmp_path / "shared-models"
    checkpoint = shared_root / "openclip_vit_l_14" / "open_clip_model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"m" * 2048)
    monkeypatch.setenv("PICPICK_MODEL_ROOT", str(shared_root))

    model = OpenCLIPEmbeddingModel(project_cache_path=tmp_path / "project")
    model.ensure_loaded()

    assert model.checkpoint_path == checkpoint


def test_openclip_rejects_unverified_managed_checkpoint(tmp_path):
    checkpoint = tmp_path / "openclip_vit_l_14" / "open_clip_model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"mock checkpoint contents")
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest_path = checkpoint.parent / "manifest.json"
    manifest = {
        "id": "openclip_vit_l_14",
        "install_state": "downloaded_unverified",
        "checksum_sha256": checksum,
        "checksum_verification": "not_verified",
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    model = OpenCLIPEmbeddingModel(model_path=checkpoint)
    with pytest.raises(RuntimeError, match="checksum has not been verified"):
        model._verify_managed_checkpoint(checkpoint)

    manifest["install_state"] = "downloaded_verified"
    manifest["checksum_verification"] = "human_confirmed"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    model._verify_managed_checkpoint(checkpoint)

    checkpoint.write_bytes(b"modified checkpoint")
    with pytest.raises(ValueError, match="does not match its verified SHA-256"):
        model._verify_managed_checkpoint(checkpoint)


def test_aesthetic_quality_runtime_returns_score_in_range(monkeypatch, tmp_path):
    _install_mock_openclip(monkeypatch, tmp_path)
    image_path = tmp_path / "quality_image.png"
    Image.new("RGB", (16, 16), color=(0, 255, 0)).save(image_path)

    analyzer = AestheticQualityAnalyzer(model_name="aesthetic_head")
    score = analyzer.analyze(image_path)

    assert score["score"] is None
    assert "aesthetic_model_unavailable" in score["flags"]
    assert score["model"] == "aesthetic_head"


def test_aesthetic_runtime_rejects_checkpoint_with_wrong_registry_checksum(tmp_path):
    checkpoint = tmp_path / "incorrect-checkpoint.pth"
    checkpoint.write_bytes(b"not the registered model")
    analyzer = AestheticQualityAnalyzer(model_path=checkpoint)

    with pytest.raises(ValueError, match="Checksum mismatch"):
        analyzer._verify_checkpoint(checkpoint)
