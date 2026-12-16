"""Capture the pinned upstream graph on CPU/CUDA or compare native Metal outputs.

From a development checkout (not the installed wheel)::

    python tools/qualify.py reference --upstream UPSTREAM --checkpoint RELEASED.pt \
        --data DATA --output RESULTS --threads 8
    python tools/qualify.py compare --reference RESULTS --weights BUNDLE --output METRICS.json

DATA contains s0310/ct.nii.gz, s1366/ct.nii.gz and s0250/ct.nii.gz from the
CC-BY-4.0 TotalSegmentator subset, DOI 10.5281/zenodo.10047263. The reference
CPU environment uses the upstream lock's Torch 2.1.2, torchvision 0.16.2, MONAI
1.3.0, NumPy 1.26.4 and NiBabel 5.3.2. The qualified CUDA environment uses Torch
2.9.1+cu130, torchvision 0.24.1, MONAI 1.6.1, NumPy 2.3.5 and NiBabel 5.4.2.
No model factory, download or unsafe pickle load is used. The unchanged image
modules and transform are loaded from --upstream. CUDA requests fail if unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray


class _ArchiveWriter(Protocol):
    def __call__(self, file: Path, **arrays: NDArray[np.float32 | np.float64]) -> None: ...


CASES = ("s0310", "s1366", "s0250", "batch2", "crop64", "crop48")


def _reference(args: argparse.Namespace) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from upstream_reference import build_reference, run_reference

    os.environ["MERLIN_REFERENCE"] = str(args.upstream)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA reference requested but this Torch environment has no CUDA device")
    device = torch.device(args.device)
    # The FP32 oracle must not silently use TF32 multiplication on CUDA.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    transform = cast(
        Callable[[dict[str, str]], Mapping[str, torch.Tensor]],
        runpy.run_path(str(args.upstream / "merlin/data/monai_transforms.py"))["ImageTransforms"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name in CASES[:3]:
        values = transform({"image": str(args.data / name / "ct.nii.gz")})["image"]
        np.save(args.output / f"{name}.npy", values.numpy()[None], allow_pickle=False)
        print(f"prepared {name}", flush=True)
    first = np.load(args.output / "s0310.npy", allow_pickle=False)
    third = np.load(args.output / "s0250.npy", allow_pickle=False)
    np.save(args.output / "batch2.npy", np.concatenate((first, third)), allow_pickle=False)
    np.save(args.output / "crop64.npy", first[:, :, 80:144, 80:144, 64:96], allow_pickle=False)
    np.save(args.output / "crop48.npy", third[:, :, 88:136, 80:144, 60:100], allow_pickle=False)
    reference = build_reference((3, 8, 36, 3))
    state = cast(
        Mapping[str, torch.Tensor],
        torch.load(str(args.checkpoint), map_location="cpu", mmap=True, weights_only=True),
    )
    prefix = "encode_image.i3_resnet."
    reference.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}, strict=True
    )
    if args.precision == "float64":
        reference = reference.double()
    reference = reference.to(device)
    arrays: dict[str, NDArray[np.float32 | np.float64]] = {}

    def capture(name: str) -> Callable[[object, object, torch.Tensor], None]:
        def hook(_module: object, _arguments: object, output: torch.Tensor) -> None:
            arrays[name] = output.detach().permute(0, 2, 3, 4, 1).cpu().numpy().copy()

        return hook

    handles = [
        reference.get_submodule(f"layer{i + 1}").register_forward_hook(capture(f"stage.{i}"))
        for i in range(4)
    ]
    for name in args.cases:
        print(f"starting {name}", flush=True)
        values = np.load(args.output / f"{name}.npy", allow_pickle=False)
        with torch.inference_mode():
            tensor = torch.tensor(values, device=device)
            if args.precision == "float64":
                tensor = tensor.double()
            pooled, phenotypes = run_reference(reference, tensor)
            arrays["pooled"] = pooled.cpu().numpy()
            arrays["phenotypes"] = phenotypes.cpu().numpy()
        cast(_ArchiveWriter, np.savez_compressed)(args.output / f"{name}.npz", **arrays)
        arrays.clear()
        print(f"captured {name}", flush=True)
    for handle in handles:
        handle.remove()


def _compare(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from medmlx_core.files import write_atomic

    from merlin_mlx import load_encoder

    encoder = load_encoder(args.weights)
    reports: dict[str, object] = {}
    failed = False
    for name in args.cases:
        native = encoder.encode(
            mx.array(np.load(args.reference / f"{name}.npy", allow_pickle=False))
        )
        if len(native.spatial) != 4:
            raise SystemExit(f"{name}: expected four spatial grids, got {len(native.spatial)}")
        actual = {"pooled": cast(NDArray[np.generic], np.asarray(native.pooled))}
        actual.update(
            {
                f"stage.{i}": cast(NDArray[np.generic], np.asarray(v))
                for i, v in enumerate(native.spatial)
            }
        )
        actual["phenotypes"] = cast(NDArray[np.generic], np.asarray(native.probabilities))
        rows: dict[str, object] = {}
        with np.load(args.reference / f"{name}.npz", allow_pickle=False) as reference:
            if len(reference.files) != len(set(reference.files)):
                raise SystemExit(f"{name}: duplicate reference outputs")
            missing = actual.keys() - reference.files
            if missing:
                raise SystemExit(f"{name}: missing reference outputs {sorted(missing)}")
            for key, value in actual.items():
                expected = reference[key]
                if value.shape != expected.shape:
                    raise SystemExit(f"{name} {key}: got {value.shape}, expected {expected.shape}")
                if value.dtype != np.float32 or not np.isfinite(value).all():
                    raise SystemExit(f"{name} {key}: expected finite FP32 model output")
                if expected.dtype not in (np.float32, np.float64) or not np.isfinite(
                    expected
                ).all():
                    raise SystemExit(f"{name} {key}: expected a finite FP32 or FP64 reference")
                # Squaring FP32 reference values can overflow and falsely report zero error.
                reference64 = expected.astype(np.float64, copy=False)
                difference = value - reference64
                grid = key.startswith("stage.")
                scale = float(np.max(np.abs(expected)))
                atol = max(2e-5, 16 * np.finfo(np.float32).eps * scale) if grid else 2e-5
                relative_l2 = float(
                    np.linalg.norm(difference.ravel())
                    / max(float(np.linalg.norm(reference64.ravel())), 1e-30)
                )
                passed = bool(
                    np.allclose(value, expected, rtol=2e-4, atol=atol)
                    and (not grid or relative_l2 < 1e-5)
                )
                failed |= not passed
                rows[key] = {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "reference_dtype": str(expected.dtype),
                    "max_abs": float(np.max(np.abs(difference))),
                    "normalized_l2": relative_l2,
                    "atol": float(atol),
                    "passed": passed,
                }
        reports[name] = rows
        print(json.dumps({name: rows}, allow_nan=False), flush=True)
    # A later incomplete case must not leave a partial report that looks successful.
    payload = json.dumps(reports, indent=2, allow_nan=False) + "\n"
    write_atomic(args.output, lambda path: path.write_text(payload))
    if failed:
        raise SystemExit("Numerical qualification failed; see per-output measurements")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reference = commands.add_parser("reference")
    for name in ("upstream", "checkpoint", "data", "output"):
        reference.add_argument(f"--{name}", type=Path, required=True)
    reference.add_argument("--threads", type=int, default=8)
    reference.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    reference.add_argument("--precision", choices=("float32", "float64"), default="float32")
    reference.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    compare = commands.add_parser("compare")
    for name in ("reference", "weights", "output"):
        compare.add_argument(f"--{name}", type=Path, required=True)
    compare.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    if args.command == "reference":
        _reference(args)
    else:
        _compare(args)


if __name__ == "__main__":
    main()
