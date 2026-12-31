"""Input, weight and cohort handling shared by the Merlin runners."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast
from zipfile import BadZipFile, ZipFile

import numpy as np
from medmlx_core.declarations import InputOption
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.weights import model_folder, weights_dir, weights_file, weights_revision
from numpy.typing import NDArray

from merlin_mlx.bundle import read_profile

if TYPE_CHECKING:
    from merlin_mlx.encoder import Encoding, ImageEncoder

type RunResult = _RunResult[dict[str, object]]

CT_INPUTS: list[InputOption] = [{"images": {"input_path": {"modality": "CT", "units": "HU"}}}]

# Each bundle's configuration comes first.
IMAGE_FILES = ("config.json", "model.safetensors", "classifier.safetensors")


def _hint(model_id: str, files: tuple[str, ...]) -> str:
    return (
        "Omit weights_path to download the converted weights, or pass the converted "
        f"folder for {model_id} containing {', '.join(files)}."
    )


@dataclass(frozen=True)
class Case:
    data: NDArray[np.float32]
    preparation: dict[str, object] | None
    targets: dict[str, Path]


def validate_input(input_path: str | Path, metadata_path: str | Path | None) -> None:
    """Check the CT and sidecar pairing without reading files."""
    source = Path(input_path)
    if isinstance(metadata_path, str) and not metadata_path.strip():
        raise InvalidInputError("metadata_path must be a nonempty path")
    # The hub converts DICOM directories to NIfTI after checking arguments.
    # Only the worker can reject a file with an unrecognized extension.
    if source.suffix.lower() != ".npy":
        if metadata_path is None:
            raise InvalidInputError(
                "CT NIfTI requires metadata_path with Modality=CT and IntensityUnits=HU"
            )
    elif metadata_path is not None:
        raise InvalidInputError("metadata_path is only valid for NIfTI input")


def read_case(
    input_path: str,
    metadata_path: str | None,
    output_dir: str,
    overwrite: bool,
    names: Mapping[str, str],
) -> Case:
    """Check the input and output paths, then read or prepare the CT tensor."""
    source = input_file("input_path", input_path).absolute()
    if not source.name.lower().endswith((".nii", ".nii.gz", ".npy")):
        raise InvalidInputError("input_path must be .nii, .nii.gz or a prepared .npy tensor")
    validate_input(source, metadata_path)
    sidecar = input_file("metadata_path", metadata_path) if metadata_path is not None else None
    targets = output_targets(
        output_dir,
        dict(names),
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
    return Case(data, preparation, targets)


def checkpoint(
    model_id: str, weights_path: str | None, files: tuple[str, ...] = IMAGE_FILES
) -> Path:
    """Resolve the bundle folder and require its files, downloading if omitted."""
    folder = model_folder(model_id, weights_path).resolve()
    if weights_path is None and not all((folder / name).is_file() for name in files):
        # A download made by merlin-mlx 0.1.0 has no classifier. The unpinned Hub
        # repository has moved on, so download its current commit again.
        folder = weights_dir(model_id, refresh=True).resolve()
    for name in files:
        if name.endswith(".safetensors"):
            weights_file(model_id, folder, name)
        elif not (folder / name).is_file():
            raise AssetNotReadyError(
                f"Merlin weights not found: {folder / name}",
                reason=f"missing {name}",
                hint=_hint(model_id, files),
            )
    return folder


def load(model_id: str, folder: Path, classes: int, *, reuse: bool) -> ImageEncoder:
    """Load the bundle and refuse one whose classifier belongs to the other model."""
    from merlin_mlx import load_encoder

    try:
        found = read_profile(folder).classes
        if found != classes:
            raise ValueError(f"classifier has {found} outputs; {model_id} needs {classes}")
        return load_encoder(folder, prepare_for_reuse=reuse)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise asset_error(model_id, folder, error, IMAGE_FILES) from error


def asset_error(
    model_id: str, folder: Path, error: Exception, files: tuple[str, ...]
) -> AssetNotReadyError:
    return AssetNotReadyError(
        f"Cannot load Merlin weights from {folder}: {error}",
        reason="mismatched weights",
        hint=_hint(model_id, files),
    )


def check_output(
    targets: Mapping[str, Path], folder: Path, files: tuple[str, ...] = IMAGE_FILES
) -> None:
    """Protect both the bundle directory and checkpoint files linked from it."""
    linked = [folder / name for name in files if (folder / name).is_symlink()]
    for target in targets.values():
        if target.parent.resolve().is_relative_to(folder):
            raise InvalidInputError("output_dir must be outside weights_path")
        if target.exists() and any(target.samefile(path) for path in linked):
            raise InvalidInputError(f"Output would replace a linked weights file: {target}")


def encode(encoder: ImageEncoder, case: Case, *, include_spatial: bool) -> Encoding:
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    try:
        return encoder.encode(mx.array(case.data), include_spatial=include_spatial)
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"Merlin encoding failed: {error}") from error


def base_metadata(model_id: str, case: Case, folder: Path) -> dict[str, object]:
    """Report fields common to both runners; callers append their outputs."""
    return {
        "model": "merlin-mlx",
        "model_id": model_id,
        "backend": "mlx.gpu",
        "dtype": "float32",
        "input_layout": "B1HWD",
        "input_shape": list(case.data.shape),
        "weights_path": str(folder.resolve()),
        "weights_revision": weights_revision(folder),
    }


def published_path(path: Path) -> str:
    """Resolve the parent only. Atomic publication replaces any symlink at the leaf."""
    return str(path.parent.resolve() / path.name)


def shortest(value: np.float32) -> float:
    """Shortest decimal that round-trips the float32 value."""
    return float(np.format_float_positional(value, unique=True))


def write_arrays(path: Path, arrays: Mapping[str, NDArray[np.float32]]) -> None:
    """Write only the declared NPY members, without pickle on any supported NumPy."""
    # Before NumPy 2.2, savez treats allow_pickle as another array name.
    with ZipFile(path, "w") as archive:
        for name, value in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.save(member, value, allow_pickle=False)


def write_json(path: Path, data: Mapping[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _identity(folder: Path, names: tuple[str, ...]) -> tuple[tuple[int, ...], ...]:
    """Detect a replaced configuration or checkpoint before reusing loaded weights."""
    try:
        files = [(folder / name).stat() for name in names]
    except OSError as error:
        raise AssetNotReadyError(f"Cannot read Merlin checkpoint: {error}") from error
    return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in files)


class Session[Encoder]:
    """Reuse one encoder across sequential cases. Each run owns its output files."""

    def __init__(
        self,
        model_id: str,
        weights_path: str | None,
        load: Callable[[Path], Encoder],
        files: tuple[str, ...] = IMAGE_FILES,
    ) -> None:
        self._load = load
        self._files = files
        self._checkpoint = checkpoint(model_id, weights_path, files)
        self._identity = _identity(self._checkpoint, files)
        self._revision = weights_revision(self._checkpoint)
        self._encoder: Encoder | None = None
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the shared encoder and any cleared MLX buffers. Repeated calls are safe."""
        had_encoder = self._encoder is not None
        self._encoder = None
        self._closed = True
        if had_encoder:
            clear_mlx_cache()

    def _prepare(self, targets: Mapping[str, Path]) -> tuple[Path, Encoder]:
        """Return the fixed weights folder and the encoder, loading it on first use."""
        if self._closed:
            raise RuntimeError("Merlin model is closed")
        if (
            _identity(self._checkpoint, self._files) != self._identity
            or weights_revision(self._checkpoint) != self._revision
        ):
            raise AssetNotReadyError("Merlin checkpoint changed; load the model again")
        check_output(targets, self._checkpoint, self._files)
        if self._encoder is None:
            self._encoder = self._load(self._checkpoint)
        return self._checkpoint, self._encoder


def clear_mlx_cache() -> None:
    """Return freed MLX allocator buffers to the system after a run or session."""
    from medmlx_core.runtime import import_mlx

    import_mlx().clear_cache()


def _read_tensor(source: Path) -> NDArray[np.float32]:
    """Read a prepared float32 ``(B, 1, H, W, D)`` tensor in [0, 1] without unpickling."""
    try:
        with source.open("rb") as stream:
            loaded: object = np.load(stream, allow_pickle=False)
            if isinstance(loaded, np.lib.npyio.NpzFile):
                loaded.close()
            elif stream.read(1):
                # np.load stops at the first array even if more scans were appended.
                raise ValueError("expected one tensor with all scans on the batch axis")
    except (OSError, ValueError, EOFError, BadZipFile) as error:
        raise InvalidInputError(f"input_path is not a readable .npy tensor: {error}") from error
    if not isinstance(loaded, np.ndarray):
        raise InvalidInputError("input_path must hold one float32 NumPy tensor")
    array = cast(NDArray[np.generic], loaded)
    if array.dtype != np.float32:
        raise InvalidInputError(f"input_path must be float32, got {array.dtype}")
    if array.ndim != 5 or array.shape[1] != 1 or min(array.shape) <= 0:
        raise InvalidInputError(f"input_path must be shaped (B, 1, H, W, D), got {array.shape}")
    data = cast(NDArray[np.float32], array)
    low, high = float(data.min()), float(data.max())
    if not math.isfinite(low) or not math.isfinite(high):
        raise InvalidInputError("input_path contains nonfinite values")
    if low < 0 or high > 1:
        raise InvalidInputError(
            f"input_path values must be between 0 and 1, got {low:g} to {high:g}. "
            "Pass the CT as NIfTI or prepare it with python -m merlin_mlx.prepare"
        )
    return data
