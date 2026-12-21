import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from defense import api
from defense.engine import DefenseUnavailable, FaceShieldEngine


class RecordingEngine:
    def __init__(self):
        self.images = []

    def status(self):
        return {"assets_present": True, "models_loaded": True, "missing_assets": []}

    def protect(self, image):
        self.images.append(image.copy())
        result = image.copy()
        result.putpixel((0, 0), (10, 20, 30))
        return result


def encoded_image(mode="RGB", size=(16, 12)):
    image = Image.new(mode, size, "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_roundtrip_is_lossless_png_and_converts_input_to_rgb():
    engine = RecordingEngine()
    with TestClient(api.create_app(engine=engine, api_key="")) as client:
        response = client.post("/generate-defense", json={"image_base64": encoded_image("RGBA")})
    assert response.status_code == 200
    result = response.json()
    assert result["media_type"] == "image/png"
    assert engine.images[0].mode == "RGB"
    output = Image.open(BytesIO(base64.b64decode(result["image_base64"])))
    assert output.size == (16, 12)
    assert output.getpixel((0, 0)) == (10, 20, 30)


@pytest.mark.parametrize("body", [{}, {"image_base64": "invalid!"}, {"image_base64": 12}, [], {"image_base64": base64.b64encode(b"not an image").decode()}])
def test_invalid_payloads_do_not_reach_engine(body):
    engine = RecordingEngine()
    with TestClient(api.create_app(engine=engine, api_key="")) as client:
        assert client.post("/generate-defense", json=body).status_code == 400
    assert engine.images == []


def test_limits_are_enforced_before_inference(monkeypatch):
    engine = RecordingEngine()
    with TestClient(api.create_app(engine=engine, api_key="")) as client:
        monkeypatch.setattr(api, "MAX_PIXELS", 100)
        assert client.post("/generate-defense", json={"image_base64": encoded_image()}).status_code == 413
        monkeypatch.setattr(api, "MAX_BODY_BYTES", 8)
        assert client.post("/generate-defense", content=b" " * 9).status_code == 413
    assert engine.images == []


def test_auth_and_busy_requests_do_not_run_inference():
    engine = RecordingEngine()
    app = api.create_app(engine=engine, api_key="test-key")
    body = {"image_base64": encoded_image()}
    with TestClient(app) as client:
        assert client.post("/generate-defense", json=body).status_code == 403
        app.state.inference_lock.acquire()
        try:
            assert client.get("/health").json()["busy"] is True
            assert client.post("/generate-defense", headers={"X-API-Key": "test-key"}, json=body).status_code == 409
        finally:
            app.state.inference_lock.release()
        assert client.post("/generate-defense", headers={"X-API-Key": "test-key"}, json=body).status_code == 200
    assert len(engine.images) == 1


def test_missing_assets_are_reported_without_loading_ml(tmp_path):
    engine = FaceShieldEngine(tmp_path)
    with TestClient(api.create_app(engine=engine, api_key="")) as client:
        health = client.get("/health").json()
        assert not health["assets_present"] and not health["models_loaded"]
        assert "arcface50_checkpoint.tar" in health["missing_assets"]
        assert client.post("/generate-defense", json={"image_base64": encoded_image()}).status_code == 503
        assert not client.get("/health").json()["busy"]


def test_engine_failure_does_not_leak_details_or_keep_lock():
    engine = RecordingEngine()
    def fail(image):
        raise RuntimeError("private backend details")
    engine.protect = fail
    with TestClient(api.create_app(engine=engine, api_key="")) as client:
        response = client.post("/generate-defense", json={"image_base64": encoded_image()})
        assert response.status_code == 500
        assert "private backend details" not in response.text
        assert client.get("/health").json()["busy"] is False


def test_ordinary_web_origins_cannot_read_cross_origin_requests():
    with TestClient(api.create_app(engine=RecordingEngine(), api_key="")) as client:
        headers = {"Origin": "https://example.com", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        assert "access-control-allow-origin" not in client.options("/generate-defense", headers=headers).headers
        headers["Origin"] = "chrome-extension://" + "a" * 32
        assert client.options("/generate-defense", headers=headers).headers["access-control-allow-origin"] == headers["Origin"]
