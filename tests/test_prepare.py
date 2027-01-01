"""CT preparation geometry, HU mapping and metadata admission contracts."""

import importlib
import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from merlin_mlx.prepare import prepare


def test_ct_preparation_preserves_physical_axes_hu_and_zero_padding(tmp_path: Path) -> None:
    """A lossless LPS reorientation must produce the same independently placed HU slab."""
    nib = importlib.import_module("nibabel")
    create = cast(Callable[[NDArray[np.float32], NDArray[np.float64]], object], nib.Nifti1Image)
    save = cast(Callable[[object, Path], None], nib.save)
    slab = np.broadcast_to(np.array([-2000, 0, 2000], np.float32)[:, None, None], (3, 5, 7))
    metadata = tmp_path / "ct.json"
    metadata.write_text(
        json.dumps({"Modality": "CT", "IntensityUnits": "HU", "SpatialUnits": "mm"})
    )
    expected = np.zeros((1, 1, 224, 224, 160), np.float32)
    expected[0, 0, 110:113, 109:114, 76:83] = np.broadcast_to(
        np.array([0, 0.5, 1], np.float32)[:, None, None], slab.shape
    )
    for orientation in ("RAS", "LPS", "PIR"):
        suffix = ".nii" if orientation == "PIR" else ".nii.gz"
        source = tmp_path / f"{orientation}{suffix}"
        output = tmp_path / ("LPS.NPY" if orientation == "LPS" else f"{orientation}.npy")
        affine = np.diag([1.5, 1.5, 3.0, 1.0])
        values = slab
        if orientation == "LPS":
            values = slab[::-1, ::-1]
            affine[0, 0], affine[1, 1] = -1.5, -1.5
            affine[0, 3], affine[1, 3] = 3, 6
        elif orientation == "PIR":
            # Axis-permuted non-diagonal affine: (P=-Y, I=-Z, R=+X) -> RAS.
            values = np.flip(slab.transpose(1, 2, 0), axis=(0, 1)).copy()
            affine = np.array(
                [
                    [0.0, 0.0, 1.5, 0.0],
                    [-1.5, 0.0, 0.0, 6.0],
                    [0.0, -3.0, 0.0, 18.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        save(create(values, affine), source)
        record = prepare(source, metadata_path=metadata, output_path=output)
        np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected)
        assert record["input_shape"] == list(expected.shape)
        assert json.loads(output.with_suffix(".json").read_text()) == record
        with pytest.raises(FileExistsError):
            prepare(source, metadata_path=metadata, output_path=output)


def test_prepare_overwrite_preserves_metadata_alias(tmp_path: Path) -> None:
    """Case-only aliases on macOS can make the output sidecar replace the CT metadata."""
    nib = importlib.import_module("nibabel")
    create = cast(Callable[[NDArray[np.float32], NDArray[np.float64]], object], nib.Nifti1Image)
    save = cast(Callable[[object, Path], None], nib.save)
    source = tmp_path / "source.nii.gz"
    save(create(np.zeros((3, 4, 5), np.float32), np.diag([1.5, 1.5, 3.0, 1.0])), source)
    metadata, record = tmp_path / "ct.json", tmp_path / "CT.json"
    original = b'{"Modality":"CT","IntensityUnits":"HU","SpatialUnits":"mm"}'
    metadata.write_bytes(original)
    if not record.exists():  # Case-sensitive filesystem
        record.hardlink_to(metadata)
    output = tmp_path / "CT.npy"
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="input"):
            prepare(source, metadata_path=metadata, output_path=output, overwrite=overwrite)
    assert metadata.read_bytes() == original
    assert not output.exists()


class _UnitHeader(Protocol):
    def set_xyzt_units(self, xyz: str) -> None: ...


class _UnitImage(Protocol):
    @property
    def header(self) -> _UnitHeader: ...


def test_meter_header_prepares_like_millimeters(tmp_path: Path) -> None:
    """A meter-unit header describes the same grid as its millimeter equivalent."""
    nib = importlib.import_module("nibabel")
    create = cast(Callable[[NDArray[np.float32], NDArray[np.float64]], _UnitImage], nib.Nifti1Image)
    save = cast(Callable[[object, Path], None], nib.save)
    values = np.broadcast_to(np.array([-2000, 0, 2000], np.float32)[:, None, None], (3, 5, 7))
    metadata = tmp_path / "ct.json"
    metadata.write_text(json.dumps({"Modality": "CT", "IntensityUnits": "HU"}))
    prepared: list[NDArray[np.float32]] = []
    for units, scale in (("mm", 1.0), ("meter", 1e-3)):
        image = create(values, np.diag([1.5 * scale, 1.5 * scale, 3.0 * scale, 1.0]))
        image.header.set_xyzt_units(units)
        source, output = tmp_path / f"{units}.nii.gz", tmp_path / f"{units}.npy"
        save(image, source)
        prepare(source, metadata_path=metadata, output_path=output)
        prepared.append(np.load(output, allow_pickle=False))
    np.testing.assert_array_equal(prepared[1], prepared[0])

    conflicting = tmp_path / "mm-units.json"
    conflicting.write_text(
        json.dumps({"Modality": "CT", "IntensityUnits": "HU", "SpatialUnits": "mm"})
    )
    with pytest.raises(ValueError, match="conflicts with the NIfTI meter header"):
        prepare(
            tmp_path / "meter.nii.gz",
            metadata_path=conflicting,
            output_path=tmp_path / "conflict.npy",
        )


@pytest.mark.parametrize("modality, units", [("MR", "HU"), ("CT", "arbitrary"), (None, "HU")])
def test_preparation_requires_ct_and_hu_evidence(
    tmp_path: Path, modality: str | None, units: str
) -> None:
    metadata = tmp_path / "source.json"
    metadata.write_text(json.dumps({"Modality": modality, "IntensityUnits": units}))
    with pytest.raises(ValueError, match="Modality=CT and IntensityUnits=HU"):
        prepare(
            tmp_path / "source.nii.gz", metadata_path=metadata, output_path=tmp_path / "out.npy"
        )


@pytest.mark.parametrize(
    "field, reason",
    [
        ('"Modality":"MR"', "Duplicate"),
        ('"extra":NaN', "nonfinite"),
        ('"extra":1e999', "nonfinite"),
    ],
)
def test_prepare_refuses_invalid_ct_metadata(tmp_path: Path, field: str, reason: str) -> None:
    metadata = tmp_path / "input.json"
    metadata.write_text(
        "{" + field + ',"Modality":"CT","IntensityUnits":"HU","SpatialUnits":"mm"}'
    )
    with pytest.raises(ValueError, match=reason):
        prepare(
            tmp_path / "scan.nii.gz", metadata_path=metadata, output_path=tmp_path / "tensor.npy"
        )


class _MutableNiftiImage(Protocol):
    def set_sform(self, affine: NDArray[np.float64], code: int) -> None: ...
    def set_qform(self, affine: None, code: int) -> None: ...


@pytest.mark.parametrize(
    "case", ["4D", "complex", "nonfinite", "unknown units", "shear", "singular"]
)
def test_preparation_refuses_unsupported_image_contracts(tmp_path: Path, case: str) -> None:
    """Refuse unusable data/geometry before publishing a prepared tensor."""
    nib = importlib.import_module("nibabel")
    create = cast(
        Callable[[NDArray[np.generic], NDArray[np.float64]], _MutableNiftiImage],
        nib.Nifti1Image,
    )
    save = cast(Callable[[object, Path], None], nib.save)
    source, output = tmp_path / "source.nii.gz", tmp_path / "out.npy"
    values: NDArray[np.generic] = np.zeros((3, 4, 5, 2) if case == "4D" else (3, 4, 5), np.float32)
    affine = np.diag([1.5, 1.5, 3.0, 1.0])
    if case == "complex":
        values = values.astype(np.complex64) + 1j
    if case == "nonfinite":
        values.flat[0] = np.nan
    if case == "shear":
        affine[0, 1] = 0.25
    image = create(values, affine)
    if case == "singular":
        singular = np.diag([1.5, 1.5, 0.0, 1.0])
        image.set_sform(singular, 1)
        image.set_qform(None, 0)
    save(image, source)
    metadata = tmp_path / "source.json"
    fields = {"Modality": "CT", "IntensityUnits": "HU"}
    if case != "unknown units":
        fields["SpatialUnits"] = "mm"
    metadata.write_text(json.dumps(fields))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            prepare(source, metadata_path=metadata, output_path=output)
    assert not output.exists()
