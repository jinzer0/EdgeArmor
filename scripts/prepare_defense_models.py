"""List required assets, optionally downloading the public SD/IP-Adapter models."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from defense.engine import FaceShieldEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--download", action="store_true", help="Download public model files (several GB)")
    args = parser.parse_args()
    engine = FaceShieldEngine(args.model_dir)
    if args.download:
        from huggingface_hub import hf_hub_download, snapshot_download

        root = engine.model_dir
        snapshot_download(
            repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
            local_dir=str(root / "stable-diffusion-v1-5"),
            allow_patterns=["model_index.json", "tokenizer/*", "text_encoder/*", "vae/*", "unet/*"],
            ignore_patterns=["*.fp16.*", "*.bin", "*.onnx", "*.msgpack"],
        )
        snapshot_download(
            repo_id="h94/IP-Adapter", local_dir=str(root / "IP-Adapter"),
            allow_patterns=["models/image_encoder/*"],
        )
        downloaded = hf_hub_download(repo_id="h94/IP-Adapter", filename="models/ip-adapter_sd15.bin")
        import shutil
        shutil.copy2(downloaded, root / "ip-adapter_sd15.bin")
    status = engine.status()
    print("Model directory:", engine.model_dir)
    if status["missing_assets"]:
        print("Missing assets:\n- " + "\n- ".join(status["missing_assets"]))
        print("See docs/image_defense.md for ArcFace weights and setup.")
        raise SystemExit(1)
    print("Required asset paths exist. Model loading and protection quality still need validation.")


if __name__ == "__main__":
    main()
