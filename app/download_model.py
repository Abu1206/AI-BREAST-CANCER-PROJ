"""Download and verify the public MMFM BUSI ultrasound checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import os
import urllib.error
import urllib.request
from pathlib import Path


URL = "https://huggingface.co/noe95/mmfm-breast-imaging-checkpoints/resolve/main/busi_resnet18_fold1.pth"
EXPECTED_SIZE = 45_845_687
EXPECTED_SHA256 = "2464ad6ae8bf61972c2b3e365304f4e10a08a8ed93f7fd1d78974c084bdfecd1"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "busi_resnet18_fold1.pth"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the public BUSI ultrasound checkpoint and verify its checksum.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.is_file() and output.stat().st_size == EXPECTED_SIZE and _sha256(output) == EXPECTED_SHA256:
        print(f"Verified checkpoint already present: {output}")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".download")
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": "LumaImagingWorkbench/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as file:
            total = 0
            while block := response.read(1024 * 1024):
                file.write(block)
                total += len(block)
                print(f"Downloaded {total:,} / {EXPECTED_SIZE:,} bytes", end="\r", flush=True)
        if partial.stat().st_size != EXPECTED_SIZE:
            raise ValueError(f"Expected {EXPECTED_SIZE:,} bytes, received {partial.stat().st_size:,}")
        checksum = _sha256(partial)
        if checksum != EXPECTED_SHA256:
            raise ValueError(f"Checkpoint checksum mismatch: {checksum}")
        os.replace(partial, output)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        partial.unlink(missing_ok=True)
        parser.error(f"Checkpoint download/verification failed: {exc}")
    print(f"\nSaved verified checkpoint: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
