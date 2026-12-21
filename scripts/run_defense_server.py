"""Start the optional defense API on the loopback interface."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description="EdgeArmor local image protection server")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run("defense.api:app", host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
