"""Run Merlin on a CT volume or prepared tensor, alone or with a shared encoder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, cast

import numpy as np
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.outputs import artifact
from medmlx_core.weights import model_folder, weights_file, weights_revision
from numpy.typing import NDArray

if TYPE_CHECKING:
    from merlin_mlx.encoder import ImageEncoder

MODEL = {
    "id": "merlin",
    "label": "Merlin 3D image encoder",
    "task": "feature-extraction",
    "run": "merlin_mlx.medmlx:run",
    "cohort": "merlin_mlx.medmlx:load_model",
    # Peak across sequential NIfTI cases with a shared encoder on an M5 Max.
    "peak_memory_gb": 1.9,
    "summary": "Extract 2,048 CT features and optional grids from NIfTI or prepared tensors.",
    "example_arguments": {
        "input_path": "ct.nii.gz",
        "metadata_path": "ct.json",
        "output_dir": "merlin_out",
    },
}

# Return value of ``merlin_mlx.medmlx.run``: the ``features`` and
# ``metadata`` roles.
type RunResult = _RunResult[dict[str, object]]
type Selection = Literal["all", "pooled"]

OUTPUT_NAMES = ("features.npz", "features.json")
_WEIGHTS_HINT = (
    "Omit weights_path to download the converted weights, or pass a merlin-mlx-image-v1 "
    "folder containing config.json and model.safetensors."
)


@dataclass(frozen=True)
class _Case:
    data: NDArray[np.float32]
    preparation: dict[str, object] | None
    features: Path
    record: Path
    selection: Selection


def _case(
    input_path: str,
    metadata_path: str | None,
    output_dir: str,
    overwrite: bool,
    output_selection: Selection,
) -> _Case:
    if output_selection not in ("all", "pooled"):
        raise InvalidInputError("output_selection must be 'all' or 'pooled'")
    source = input_file("input_path", input_path).absolute()
    sidecar = None
    if source.name.lower().endswith((".nii", ".nii.gz")):
        if metadata_path is None:
            raise InvalidInputError(
                "CT NIfTI requires metadata_path with Modality=CT and IntensityUnits=HU"
            )
        sidecar = input_file("metadata_path", metadata_path)
    elif source.suffix.lower() == ".npy":
        if metadata_path is not None:
            raise InvalidInputError("metadata_path is only valid for NIfTI input")
    else:
        raise InvalidInputError("input_path must be .nii, .nii.gz or a prepared .npy tensor")
    targets = output_targets(
        output_dir,
        {"features": OUTPUT_NAMES[0], "metadata": OUTPUT_NAMES[1]},
        overwrite=overwrite,
        inputs=[source] if sidecar is None else [source, sidecar],
    )
    preparation = None
    if sidecar is None:
        data = _read_tensor(source)
    else:
        from merlin_mlx.prepare import prepare_volume

        try:
            data, preparation = prepare_volume(source, sidecar)
        except InvalidInputError:
            raise
        except (ValueError, OSError, EOFError) as error:
            raise InvalidInputError(f"Cannot prepare CT input: {error}") from error
    return _Case(data, preparation, targets["features"], targets["metadata"], output_selection)


def _checkpoint(weights_path: str | None) -> Path:
    checkpoint = model_folder("merlin", weights_path).resolve()
    weights_file("merlin", checkpoint, "model.safetensors")
    if not (checkpoint / "config.json").is_file():
        raise AssetNotReadyError(
            f"Merlin weights not found: {checkpoint / 'config.json'}",
            reason="missing config.json",
            hint=_WEIGHTS_HINT,
        )
    return checkpoint


def _load(checkpoint: Path, *, reuse: bool) -> ImageEncoder:
    from medmlx_core.runtime import import_mlx

    from merlin_mlx import load_encoder

    import_mlx()
    try:
        return load_encoder(checkpoint, prepare_for_reuse=reuse)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise AssetNotReadyError(
            f"Cannot load Merlin weights from {checkpoint}: {error}",
            reason="mismatched weights",
            hint=_WEIGHTS_HINT,
        ) from error


def _check_output(case: _Case, checkpoint: Path) -> None:
    if case.features.parent.resolve().is_relative_to(checkpoint):
        raise InvalidInputError("output_dir must be outside weights_path")


def run(
    *,
    input_path: str,
    output_dir: str,
    metadata_path: str | None = None,
    weights_path: str | None = None,
    overwrite: bool = False,
    output_selection: Literal["all", "pooled"] = "all",
) -> RunResult:
    """Extract features from one CT NIfTI or a prepared float32 tensor.

    Args:
        input_path: Scalar 3D .nii or .nii.gz, or finite .npy in (B, 1, H, W, D) order.
        output_dir: Directory outside the weights for features.npz and features.json.
        metadata_path: Required only for NIfTI. JSON must establish CT, HU and mm
            (the header can establish mm). See merlin_mlx.prepare.prepare.
        weights_path: Converted bundle directory. Omit to download on first use.
        overwrite: Allow replacement of existing output files.
        output_selection: Save the pooled vector and four grids ("all") or just "pooled".

    Returns:
        Absolute output paths, artifacts and the JSON report, including grid layouts
        and, for NIfTI, the transforms applied in memory.
    """
    case = _case(input_path, metadata_path, output_dir, overwrite, output_selection)
    checkpoint = _checkpoint(weights_path)
    _check_output(case, checkpoint)
    return _encode(case, checkpoint, _load(checkpoint, reuse=False))


def _identity(checkpoint: Path) -> tuple[tuple[int, ...], ...]:
    """Detect a replaced configuration or checkpoint before reusing loaded weights."""
    try:
        files = [(checkpoint / name).stat() for name in ("config.json", "model.safetensors")]
    except OSError as error:
        raise AssetNotReadyError(f"Cannot read Merlin checkpoint: {error}") from error
    return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in files)


class MerlinModel:
    """Reuse one encoder across sequential cases. Each run owns its output files."""

    def __init__(self, *, weights_path: str | None = None) -> None:
        self._checkpoint = _checkpoint(weights_path)
        self._identity = _identity(self._checkpoint)
        self._revision = weights_revision(self._checkpoint)
        self._encoder: ImageEncoder | None = None
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the shared encoder. Repeated calls are safe."""
        self._encoder = None
        self._closed = True

    def run(
        self,
        *,
        input_path: str,
        output_dir: str,
        metadata_path: str | None = None,
        overwrite: bool = False,
        output_selection: Literal["all", "pooled"] = "all",
    ) -> RunResult:
        """Use the same inputs and outputs as run(), with the cohort's fixed weights."""
        if self._closed:
            raise RuntimeError("Merlin model is closed")
        case = _case(input_path, metadata_path, output_dir, overwrite, output_selection)
        _check_output(case, self._checkpoint)
        if (
            _identity(self._checkpoint) != self._identity
            or weights_revision(self._checkpoint) != self._revision
        ):
            raise AssetNotReadyError("Merlin checkpoint changed; load the model again")
        if self._encoder is None:
            self._encoder = _load(self._checkpoint, reuse=True)
        return _encode(case, self._checkpoint, self._encoder)


def load_model(*, weights_path: str | None = None) -> MerlinModel:
    """Resolve the bundle now and initialize its encoder on the first valid case."""
    return MerlinModel(weights_path=weights_path)


def _encode(case: _Case, checkpoint: Path, encoder: ImageEncoder) -> RunResult:
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    features, record, data = case.features, case.record, case.data
    try:
        result = encoder.encode(mx.array(data))
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"Merlin encoding failed: {error}") from error
    arrays = {"pooled": np.asarray(result.pooled, dtype=np.float32)}
    semantics = {"pooled": "Unnormalized final-stage spatial mean with upstream leading axis"}
    if case.selection == "all":
        arrays.update(
            {
                f"stage.{i}": np.asarray(value, dtype=np.float32)
                for i, value in enumerate(result.spatial)
            }
        )
        semantics["stage.0-stage.3"] = "Post-ReLU layer1-layer4 grids; no physical-space mapping"
    metadata: dict[str, object] = {
        "model": "merlin-mlx",
        "backend": "mlx.gpu",
        "dtype": "float32",
        "input_layout": "B1HWD",
        "input_shape": list(data.shape),
        "weights_path": str(checkpoint.resolve()),
        "weights_revision": weights_revision(checkpoint),
        "features_path": str(features.resolve()),
        "arrays": {
            name: {"shape": list(value.shape), "layout": "1BC" if name == "pooled" else "BDHWC"}
            for name, value in arrays.items()
        },
        "feature_semantics": semantics,
        "output_selection": case.selection,
    }
    if case.preparation is not None:
        metadata["preparation"] = case.preparation
    publish(
        {
            features: lambda path: np.savez(path, allow_pickle=False, **arrays),
            record: lambda path: path.write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            ),
        }
    )
    return {
        "outputs": {
            "features": str(features.resolve()),
            "metadata": str(record.resolve()),
        },
        "artifacts": {
            "features": artifact(kind="feature_tensor", coordinate_space="not_applicable"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": metadata,
    }


def _read_tensor(source: Path) -> NDArray[np.float32]:
    """Read a finite float32 ``(B, 1, H, W, D)`` tensor without unpickling."""
    try:
        with source.open("rb") as stream:
            loaded: object = np.load(stream, allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        raise InvalidInputError(f"input_path is not a readable .npy tensor: {error}") from error
    if not isinstance(loaded, np.ndarray):
        raise InvalidInputError("input_path must hold one float32 NumPy tensor")
    array = cast(NDArray[np.generic], loaded)
    if array.dtype != np.float32:
        raise InvalidInputError(f"input_path must be float32, got {array.dtype}")
    if array.ndim != 5 or array.shape[1] != 1 or min(array.shape) <= 0:
        raise InvalidInputError(f"input_path must be shaped (B, 1, H, W, D), got {array.shape}")
    data = cast(NDArray[np.float32], array)
    if not np.all(np.isfinite(data)):
        raise InvalidInputError("input_path contains nonfinite values")
    return data
