"""Exercise real protection tensor/I/O flow with model stand-ins, without weights."""

from types import SimpleNamespace

from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from defense.faceshield import attack as backend


class TinyVAE:
    dtype = torch.float32
    config = SimpleNamespace(scaling_factor=1.0)

    def encode(self, values):
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: values))


def test_protection_execution_uses_cpu_and_cleans_scratch(monkeypatch, tmp_path):
    from defense.faceshield.utils.landmark.arcface_attack import AttackArcFace

    monkeypatch.setattr(backend.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(backend, "mtcnn_attack", lambda image, **kwargs: image.mean())
    embedder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    models = {
        "vae": TinyVAE(), "unet": lambda *args, **kwargs: 0,
        "image_encoder": lambda image: SimpleNamespace(image_embeds=image.mean(dim=(2, 3))),
        "face_embedder50": embedder, "face_embedder100": embedder,
        "id_preprocess": AttackArcFace(), "image_proj_model": lambda values: values.unsqueeze(1),
        "image_preprocess": lambda image: image,
        "encoder_hidden_states": torch.zeros(1, 1, 3),
    }
    result = backend.attack(models, Image.new("RGB", (64, 64), (150, 130, 100)), total_iter=1)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)
    assert list(tmp_path.iterdir()) == []
    assert result.getpixel((32, 32)) != (150, 130, 100)


def test_failed_protection_also_cleans_scratch(monkeypatch, tmp_path):
    monkeypatch.setattr(backend.tempfile, "tempdir", str(tmp_path))
    def broken(*args, **kwargs):
        raise RuntimeError("simulated preprocessing failure")
    monkeypatch.setattr(backend, "face_detection_mask", broken)
    models = {name: None for name in ["vae", "unet", "image_encoder", "face_embedder50", "face_embedder100", "id_preprocess", "image_proj_model", "image_preprocess", "encoder_hidden_states"]}
    with pytest.raises(RuntimeError, match="preprocessing failure"):
        backend.attack(models, Image.new("RGB", (64, 64)), total_iter=1)
    assert list(tmp_path.iterdir()) == []
