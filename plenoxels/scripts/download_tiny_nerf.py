#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from plenoxels_tiny.config import DEFAULT_CONFIG, load_config
from plenoxels_tiny.datasets import load_tiny_nerf


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Tiny-NeRF NPZ dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    destination = Path(config["dataset"]["path"])
    url = config["dataset"]["url"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
    except (OSError, URLError) as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download Tiny-NeRF from {url}: {error}") from error
    try:
        load_tiny_nerf(temporary_path, downsample=config["dataset"]["downsample"])
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Downloaded Tiny-NeRF dataset to {destination}")


if __name__ == "__main__":
    main()
