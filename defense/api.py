"""Local FaceShield API. Run with scripts/run_defense_server.py."""

import base64
import binascii
import hmac
import json
import logging
import os
import threading
import time
import warnings
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from defense.engine import DefenseUnavailable, FaceShieldEngine

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = 14 * 1024 * 1024
MAX_PIXELS = 20_000_000
LOGGER = logging.getLogger(__name__)


def decode_image(encoded):
    if not isinstance(encoded, str) or not encoded:
        raise HTTPException(400, "image_base64에 이미지 데이터를 넣어 주세요.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(400, "올바른 Base64 이미지가 아닙니다.") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "이미지는 10MB 이하여야 합니다.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    raise HTTPException(400, "JPEG, PNG, WEBP 이미지만 지원합니다.")
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, "이미지는 2천만 픽셀 이하여야 합니다.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(413, "이미지 해상도가 너무 큽니다.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, "이미지 파일을 읽을 수 없습니다.") from exc


def create_app(engine=None, api_key=None):
    engine = engine if engine is not None else FaceShieldEngine()
    api_key = os.environ.get("EDGEARMOR_DEFENSE_API_KEY", "") if api_key is None else api_key
    app = FastAPI(title="EdgeArmor Image Defense", version="0.2.0")
    app.state.engine = engine
    app.state.inference_lock = threading.Lock()
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"chrome-extension://[a-p]{32}",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "edgearmor-defense", "busy": app.state.inference_lock.locked(), **engine.status()}

    @app.post("/generate-defense")
    async def generate_defense(request: Request):
        if api_key and not hmac.compare_digest(request.headers.get("X-API-Key", "").encode(), api_key.encode()):
            raise HTTPException(403, "방어 서버 API 키가 올바르지 않습니다.")
        chunks = bytearray()
        async for chunk in request.stream():
            chunks.extend(chunk)
            if len(chunks) > MAX_BODY_BYTES:
                raise HTTPException(413, "요청 데이터가 너무 큽니다.")
        try:
            payload = json.loads(chunks)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, "JSON 요청 본문이 필요합니다.") from exc
        if not isinstance(payload, dict):
            raise HTTPException(400, "JSON 객체가 필요합니다.")
        image = decode_image(payload.get("image_base64"))
        if not app.state.inference_lock.acquire(blocking=False):
            raise HTTPException(409, "다른 이미지 보호 작업이 실행 중입니다. 완료 후 다시 시도하세요.")
        started = time.perf_counter()
        try:
            protected = await run_in_threadpool(engine.protect, image)
            if not isinstance(protected, Image.Image):
                raise RuntimeError("The protection engine did not return an image")
            buffer = BytesIO()
            # Lossless PNG avoids the extra JPEG recompression in the original API.
            protected.save(buffer, format="PNG")
            return {
                "status": "success", "media_type": "image/png",
                "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "width": protected.width, "height": protected.height,
                "server_elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        except DefenseUnavailable as exc:
            LOGGER.exception("Defense model is not ready")
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Image protection failed")
            raise HTTPException(500, "이미지 보호에 실패했습니다. 방어 서버 로그를 확인하세요.") from exc
        finally:
            app.state.inference_lock.release()

    return app


app = create_app()
