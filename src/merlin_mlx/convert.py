"""Explicit CPU-only .pt -> FP32 MLX image-tower bundle conversion.

The source checkpoint is preserved. No neural inference is run here. Install the
``convert`` extra and run ``python -m merlin_mlx.convert SOURCE --output BUNDLE``.
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import numpy as np
import torch

from merlin_mlx.bundle import DEFAULT_PROFILE, Profile, expected_shapes


def convert(source: Path, destination: Path, profile: Profile = DEFAULT_PROFILE) -> None:
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    loaded: object = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(loaded, Mapping):
        raise ValueError("Expected a Merlin state dictionary")
    raw = cast(Mapping[object, object], loaded)
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in raw.items()):
        raise ValueError("Expected string keys and Torch tensors in the Merlin state dictionary")
    state = cast(Mapping[str, torch.Tensor], raw)
    prefix = "encode_image.i3_resnet."
    expected = expected_shapes(profile)
    tensors: dict[str, np.typing.NDArray[np.float32]] = {}
    for name, value in state.items():
        if not name.startswith(prefix):
            continue
        key = name.removeprefix(prefix)
        if key.endswith("num_batches_tracked") or key.startswith(
            ("classifier.", "contrastive_head.")
        ):
            continue
        if key not in expected or value.dtype != torch.float32:
            raise ValueError(f"Unsupported Merlin image tensor: {name}")
        array = value.detach().cpu().numpy()
        if array.ndim == 5:
            array = array.transpose(0, 2, 3, 4, 1)
        if array.shape != expected[key] or not np.isfinite(array).all():
            raise ValueError(f"Invalid Merlin image tensor: {name}")
        tensors[key] = np.ascontiguousarray(array)
    if tensors.keys() != expected.keys():
        raise ValueError(
            f"Missing Merlin image tensors: {sorted(expected.keys() - tensors.keys())}"
        )
    destination.mkdir(parents=True)
    try:
        save = cast(
            Callable[[dict[str, np.typing.NDArray[np.float32]], Path], None],
            importlib.import_module("safetensors.numpy").save_file,
        )
        save(tensors, destination / "model.safetensors")
        (destination / "config.json").write_text(
            json.dumps(
                {
                    "format": "merlin-mlx-image-v1",
                    "depths": profile.depths,
                    "dtype": "float32",
                    "input_layout": "B1HWD",
                    "source_name": source.name,
                },
                indent=2,
            )
            + "\n"
        )
    except BaseException:
        for name in ("model.safetensors", "config.json"):
            (destination / name).unlink(missing_ok=True)
        destination.rmdir()
        raise


def main() -> None:
    """Convert one explicitly supplied local checkpoint without downloading assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
