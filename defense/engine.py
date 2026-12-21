"""Lazy model loading keeps API setup independent of the optional ML environment."""

import os
from pathlib import Path
from PIL import ImageOps


class DefenseUnavailable(RuntimeError):
    pass


class FaceShieldEngine:
    def __init__(self, model_dir=None):
        default = Path(__file__).resolve().parents[1] / "artifacts" / "defense"
        self.model_dir = Path(model_dir or os.environ.get("EDGEARMOR_DEFENSE_MODELS", default)).resolve()
        self.models = None

    def required_assets(self):
        return {
            "stable-diffusion-v1-5/model_index.json": self.model_dir / "stable-diffusion-v1-5/model_index.json",
            "IP-Adapter/models/image_encoder/config.json": self.model_dir / "IP-Adapter/models/image_encoder/config.json",
            "arcface50_checkpoint.tar": self.model_dir / "arcface50_checkpoint.tar",
            "arcface100_checkpoint.tar": self.model_dir / "arcface100_checkpoint.tar",
            "ip-adapter_sd15.bin": self.model_dir / "ip-adapter_sd15.bin",
        }

    def status(self):
        missing = [name for name, path in self.required_assets().items() if not path.is_file()]
        return {"assets_present": not missing, "models_loaded": self.models is not None, "missing_assets": missing}

    def protect(self, image):
        missing = self.status()["missing_assets"]
        if missing:
            raise DefenseUnavailable("필수 방어 모델이 없습니다: " + ", ".join(missing))
        # Heavy imports happen only on the first image request.
        try:
            from defense.faceshield.attack import attack, load_models
        except ImportError as exc:
            raise DefenseUnavailable("방어 모델 의존성이 없습니다. defense/requirements-models.txt를 설치하세요.") from exc
        if self.models is None:
            root = self.model_dir
            try:
                self.models = load_models(
                    unet_config_path=str(Path(__file__).parent / "faceshield/utils/unet/unet_config15.json"),
                    model_path=str(root / "stable-diffusion-v1-5"),
                    image_encoder_path=str(root / "IP-Adapter"),
                    pretrained_arcface50_path=str(root / "arcface50_checkpoint.tar"),
                    pretrained_arcface100_path=str(root / "arcface100_checkpoint.tar"),
                    pretrained_ip_adapter_path=str(root / "ip-adapter_sd15.bin"),
                )
            except Exception as exc:
                raise DefenseUnavailable("방어 모델 초기화에 실패했습니다. 모델 파일과 서버 로그를 확인하세요.") from exc
        # Keep the long edge <=512 and align VAE input dimensions to multiples of 8.
        # Padding is removed from the result; the original aspect ratio is preserved.
        resized = ImageOps.contain(image, (512, 512))
        width, height = resized.size
        padded = ImageOps.expand(resized, (
            0, 0, max(64, (width + 7) // 8 * 8) - width,
            max(64, (height + 7) // 8 * 8) - height,
        ))
        result = attack(models=self.models, image_path=padded, total_iter=30, noise_clamp=12)
        return result.crop((0, 0, width, height))
