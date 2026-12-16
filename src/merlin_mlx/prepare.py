"""Prepare HU-calibrated CT NIfTI volumes with Merlin's MONAI transform sequence.

Modality and intensity units come from an explicit metadata sidecar, never a filename
or voxel values.
Network execution remains a separate native MLX operation.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
from medmlx_core.files import output_targets, publish
from medmlx_core.geometry import torch_mm
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.transforms import (
    Float32Array,
    Float64Array,
    orient,
    scale_intensity_range,
    spacing_grid,
)
from medmlx_core.volumes import read_monai_volume

UPSTREAM_REVISION = "e1552df771367aa2589ec7dcfd3151dc91f8ce74"
SPACING = (1.5, 1.5, 3.0)
SHAPE = (224, 224, 160)


def _translate_affine(affine: Float64Array, shift: Sequence[int]) -> Float64Array:
    """Apply an integer voxel-space translation matching MONAI pad/crop meta tracking."""
    xform = np.eye(4, dtype=np.float64)
    xform[:3, 3] = shift
    return torch_mm(affine, xform)


def pad_and_center_crop(
    data: Float32Array, affine: Float64Array, target_shape: tuple[int, int, int]
) -> tuple[Float32Array, Float64Array]:
    """Symmetrically zero-pad and center-crop channel-first ``(C, H, W, D)`` to ``target_shape``."""
    pad_widths: list[tuple[int, int]] = []
    pad_shifts: list[int] = []
    for size, target in zip(data.shape[1:], target_shape, strict=True):
        width = max(target - size, 0)
        before = width // 2
        pad_widths.append((before, width - before))
        pad_shifts.append(-before)
    if any(before or after for before, after in pad_widths):
        data = np.pad(data, [(0, 0), *pad_widths], mode="constant", constant_values=0.0)
        affine = _translate_affine(affine, pad_shifts)
    crop_slices: list[slice] = []
    crop_shifts: list[int] = []
    for size, target in zip(data.shape[1:], target_shape, strict=True):
        start = max((size // 2) - (target // 2), 0)
        crop_slices.append(slice(start, start + target))
        crop_shifts.append(start)
    if any(
        s.start != 0 or s.stop != size for s, size in zip(crop_slices, data.shape[1:], strict=True)
    ):
        data = data[(slice(None), *crop_slices)]
        affine = _translate_affine(affine, crop_shifts)
    return np.ascontiguousarray(data, dtype=np.float32), affine


def prepare(
    input_path: str | Path,
    *,
    metadata_path: str | Path,
    output_path: str | Path,
    overwrite: bool = False,
) -> dict[str, object]:
    """Write float32 ``(1,1,224,224,160)`` input and a preparation JSON sidecar.

    ``metadata_path`` must identify ``Modality: CT`` and ``IntensityUnits: HU``
    from acquisition or dataset documentation. Meter and micron headers are
    converted to mm. Unknown NIfTI spatial units need an explicit
    ``SpatialUnits: mm`` in that metadata; conflicting units fail.
    Only finite, scalar 3D NIfTI volumes with an invertible orthogonal affine and
    consistent coded qform/sform are supported. NIfTI slope/intercept are applied
    by its loader, and ``medmlx_core`` reproduces MONAI's RAS orientation,
    bilinear spacing, HU scaling, zero padding, and center cropping.
    """
    source = Path(input_path).expanduser().resolve()
    metadata_file = Path(metadata_path).expanduser().resolve()
    output = Path(output_path).expanduser().absolute()
    record = output.with_suffix(".json")
    if not source.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("input_path must be a scalar 3D NIfTI (.nii or .nii.gz)")
    if output.suffix.lower() != ".npy":
        raise ValueError("output_path must end in .npy")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be true or false")
    # Check input aliases before suggesting overwrite. Standalone preparation
    # raises FileExistsError for ordinary reruns, so it handles that check below.
    output_targets(
        output.parent,
        {"tensor": output.name, "metadata": record.name},
        overwrite=True,
        inputs=[source, metadata_file],
    )
    if not overwrite:
        for target in (output, record):
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Output exists: {target}; pass overwrite=True")
    values, result = prepare_volume(source, metadata_file, include_source_details=True)

    def write_tensor(path: Path) -> None:
        # A stream keeps NumPy from appending another suffix to an uppercase .NPY.
        with path.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)

    publish(
        {
            output: write_tensor,
            record: lambda path: path.write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            ),
        }
    )
    return result


def _metadata_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Refuse duplicate fields before JSON decoding discards conflicting CT evidence."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in CT metadata")
    return fields


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("CT metadata contains a nonfinite number")
    return number


def prepare_volume(
    source: Path, metadata_file: Path, *, include_source_details: bool = False
) -> tuple[Float32Array, dict[str, object]]:
    """Prepare a CT in memory, keeping full source details only for the standalone sidecar."""
    raw: object = json.loads(
        metadata_file.read_text(),
        object_pairs_hook=_metadata_fields,
        parse_float=_finite_number,
        parse_constant=_finite_number,
    )
    if not isinstance(raw, dict):
        raise ValueError("Expected a CT metadata object")
    metadata = cast(dict[str, object], raw)
    if metadata.get("Modality") != "CT" or metadata.get("IntensityUnits") != "HU":
        raise ValueError("Metadata must establish Modality=CT and IntensityUnits=HU")

    image = read_monai_volume(source, role="input_path")
    affine = image.affine
    basis = affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if not np.isfinite(spacing).all() or not np.all(spacing > 0):
        raise ValueError("Sheared or singular NIfTI affines are unsupported")
    directions = basis / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0, atol=1e-5):
        raise ValueError("Sheared or singular NIfTI affines are unsupported")
    qform = image.qform if image.qform_code else None
    sform = image.sform if image.sform_code else None
    if qform is not None and sform is not None and not np.allclose(qform, sform, rtol=0, atol=1e-4):
        raise ValueError("Coded qform and sform disagree")
    if not (image.qform_code or image.sform_code):
        raise ValueError("NIfTI needs a coded qform or sform to establish orientation")
    # The reader already gives the affine in mm, converting meter and micron headers
    # and refusing any other unit code.
    unit_code = int(image.header["xyzt_units"]) & 0x07
    spatial_units = {0: "unknown", 1: "meter", 2: "mm", 3: "micron"}[unit_code]
    declared_units = metadata.get("SpatialUnits")
    if declared_units not in (None, "mm"):
        raise ValueError("SpatialUnits metadata must be mm when given")
    if declared_units == "mm" and spatial_units in ("meter", "micron"):
        raise ValueError(f"SpatialUnits=mm conflicts with the NIfTI {spatial_units} header")
    if spatial_units == "unknown" and declared_units != "mm":
        raise ValueError("Unknown NIfTI units require authoritative SpatialUnits=mm metadata")

    # Keep the pinned upstream sequence, including edge resampling and zero
    # padding AFTER scaling (padding is therefore equivalent to -1000 HU).
    oriented, current_affine = orient(image.data[None], affine, "RAS")
    target_affine, target_shape = spacing_grid(current_affine, oriented.shape[1:], SPACING)
    resampled, current_affine = bundle_resample(
        oriented, current_affine, target_affine, target_shape, arithmetic="aten"
    )
    scaled = scale_intensity_range(resampled, -1000.0, 1000.0, 0.0, 1.0)
    cropped, prepared_affine = pad_and_center_crop(scaled, current_affine, SHAPE)
    values = cropped[None]
    if values.shape != (1, 1, *SHAPE) or not np.isfinite(values).all():
        raise ValueError("Preprocessing did not produce finite float32 (1,1,224,224,160)")
    result: dict[str, object] = {
        "source_metadata": {
            key: metadata[key]
            for key in ("Modality", "IntensityUnits", "SpatialUnits")
            if key in metadata
        },
        "source_shape": list(image.data.shape),
        "source_affine": affine.tolist(),
        "source_spacing": spacing.tolist(),
        "source_spatial_units": spatial_units,
        "qform_code": image.qform_code,
        "sform_code": image.sform_code,
        "upstream_revision": UPSTREAM_REVISION,
        "recipe": "RAS; spacing 1.5,1.5,3 mm bilinear; clip HU [-1000,1000] to [0,1]; "
        "symmetric zero pad; center crop 224,224,160",
        "prepared_affine": prepared_affine.tolist(),
        "input_layout": "B1HWD",
        "input_shape": list(values.shape),
        "dtype": "float32",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("medmlx-core", "nibabel", "numpy", "mlx")
        },
    }
    if include_source_details:
        result["source_name"] = source.name
        result["source_metadata"] = metadata
    return values, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare(
        args.input, metadata_path=args.metadata, output_path=args.output, overwrite=args.overwrite
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
