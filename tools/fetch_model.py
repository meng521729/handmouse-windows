"""Fetch and verify the fixed official Hand Landmarker model."""

import argparse
from hashlib import file_digest, sha256
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_SIZE = 7_819_105
DEFAULT_DESTINATION = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def fetch(destination: Path) -> str:
    if destination.exists():
        with destination.open("rb") as existing:
            actual = file_digest(existing, "sha256").hexdigest()
        if actual != MODEL_SHA256:
            raise ValueError(f"Existing model SHA-256 mismatch: {destination}: {actual}")
        return "cached and verified"

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        digest = sha256()
        size = 0
        with urlopen(MODEL_URL, timeout=35) as source:
            with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                while data := source.read(64 * 1024):
                    size += len(data)
                    if size > MODEL_SIZE:
                        raise ValueError(f"Model is larger than expected: {MODEL_SIZE} bytes")
                    temporary.write(data)
                    digest.update(data)
        if size != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
            raise ValueError(f"Download verification failed: {size} bytes, SHA-256 {digest.hexdigest()}")
        os.replace(temporary_path, destination)
        return "downloaded and verified"
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    try:
        status = fetch(args.out)
    except (OSError, ValueError) as error:
        print(f"Model setup failed: {error}", file=sys.stderr)
        return 1
    print(f"{status}: {args.out}")
    print(f"URL: {MODEL_URL}")
    print(f"SHA-256: {MODEL_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
