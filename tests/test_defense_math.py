import sys
import types

from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from defense.faceshield.utils.utils import scale_tensor, calculate_gradients, apply_gaussian
from defense.faceshield.utils.dct import make_dct_basis, blockfy, encode, decode, deblockfy
from defense.faceshield.utils.landmark.mtcnn_attack import run_first_stage
from defense.engine import FaceShieldEngine


def test_constant_gradient_is_finite_and_cpu_filters_stay_on_cpu():
    image = torch.ones(1, 3, 24, 24)
    normalized = scale_tensor(image)
    assert torch.isfinite(normalized).all()
    assert normalized.count_nonzero() == 0
    gx, gy = calculate_gradients(image)
    assert gx.device.type == gy.device.type == "cpu"
    blurred = apply_gaussian(None, image, torch.ones_like(image))
    assert blurred.shape == image.shape and torch.isfinite(blurred).all()


def test_dct_roundtrip_preserves_odd_sized_images():
    image = torch.randn(1, 3, 19, 27)
    basis = make_dct_basis(8, "cpu")
    blocks, padding = blockfy(image, 8)
    restored = deblockfy(decode(encode(blocks, basis), basis), padding)
    assert restored.shape == image.shape
    torch.testing.assert_close(restored, image, atol=1e-5, rtol=1e-5)


def test_area_resampling_keeps_input_gradients_without_large_tensor():
    image = torch.randn(1, 3, 128, 192, requires_grad=True)
    bilinear, area = run_first_stage(image, lambda x: x.square(), 0.1)
    assert bilinear.shape == area.shape == (1, 3, 13, 20)
    (bilinear.mean() + area.mean()).backward()
    assert torch.isfinite(image.grad).all() and image.grad.count_nonzero() > 0


def test_engine_padding_and_crop_preserve_aspect_ratio(monkeypatch, tmp_path):
    engine = FaceShieldEngine(tmp_path)
    for path in engine.required_assets().values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    engine.models = {"test": True}
    sizes = []
    def fake_attack(**kwargs):
        image = kwargs["image_path"]
        sizes.append(image.size)
        return image.copy()
    fake = types.ModuleType("defense.faceshield.attack")
    fake.attack, fake.load_models = fake_attack, lambda **kwargs: None
    monkeypatch.setitem(sys.modules, "defense.faceshield.attack", fake)
    result = engine.protect(Image.new("RGB", (1024, 500)))
    assert sizes == [(512, 256)]
    assert result.size == (512, 250)
