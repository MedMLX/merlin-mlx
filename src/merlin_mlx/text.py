"""Embed report text in Merlin's image-text space and score it against CT features."""

from __future__ import annotations

import zlib
from lzma import LZMAError
from pathlib import Path
from typing import TYPE_CHECKING, cast
from zipfile import BadZipFile

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.outputs import artifact
from medmlx_core.weights import weights_revision
from numpy.typing import NDArray

from merlin_mlx._runner import (
    RunResult,
    Session,
    asset_error,
    check_output,
    checkpoint,
    clear_mlx_cache,
    published_path,
    shortest,
    write_arrays,
    write_json,
)
from merlin_mlx.text_encoder import IMAGE_FEATURES, TEXT_MODEL_ID, sanitize

if TYPE_CHECKING:
    from merlin_mlx.text_encoder import TextEncoder

MODEL_ID = TEXT_MODEL_ID
MODEL: ModelDeclaration = {
    "id": MODEL_ID,
    "label": "Merlin report text encoder",
    "task": "feature-extraction",
    "run": "merlin_mlx.text:run",
    "cohort": "merlin_mlx.text:load_model",
    "validate_arguments": "merlin_mlx.text:validate_arguments",
    # Report and prompt embeddings with image scoring on an M5 Max.
    "peak_memory_gb": 0.7,
    "summary": (
        "Embed radiology report text in Merlin's image-text space and score it "
        "against Merlin CT features."
    ),
    "example_arguments": {
        "text": ["Cirrhosis with ascites.", "Normal liver."],
        "features_path": "merlin_out/features.npz",
        "output_dir": "merlin_text_out",
    },
}

# ``run`` returns the ``embeddings`` and ``metadata`` roles.
OUTPUT_NAMES = {"embeddings": "text_embeddings.npz", "metadata": "text.json"}
TEXT_FILES = ("config.json", "text.safetensors", "projection.safetensors", "tokenizer.json")


def _texts(text: object) -> list[str]:
    """Accept one string or a nonempty list of strings, each with a word or symbol."""
    items = [text] if isinstance(text, str) else text
    if not isinstance(items, list) or not items:
        raise InvalidInputError("text must be a string or a nonempty list of strings")
    texts = cast(list[object], items)
    if not all(isinstance(item, str) and sanitize(item) for item in texts):
        raise InvalidInputError("Each text must be a string with at least one word or symbol")
    return cast(list[str], texts)


def _validate_features_path(features_path: object) -> None:
    if features_path is None:
        return
    if isinstance(features_path, str):
        if not features_path.strip():
            raise InvalidInputError("features_path must be a features.npz written by merlin")
        path = Path(features_path)
    elif isinstance(features_path, Path):
        if not features_path.parts:
            raise InvalidInputError("features_path must be a features.npz written by merlin")
        path = features_path
    else:
        raise InvalidInputError("features_path must be a features.npz written by merlin")
    if path.suffix.lower() != ".npz":
        raise InvalidInputError("features_path must be a features.npz written by merlin")


def validate_arguments(
    *,
    text: object,
    features_path: object = None,
    **_: object,
) -> None:
    """Check text inputs and features_path suffix without reading files."""
    _texts(text)
    _validate_features_path(features_path)


def _pooled(features_path: str | None) -> tuple[Path | None, NDArray[np.float32] | None]:
    """Read the (B, 2048) pooled vectors from a ``merlin`` features.npz."""
    if features_path is None:
        return None, None
    source = input_file("features_path", features_path).absolute()
    if source.suffix.lower() != ".npz":
        raise InvalidInputError("features_path must be a features.npz written by merlin")
    try:
        saved: np.lib.npyio.NpzFile[np.generic] | NDArray[np.generic] = np.load(
            source, allow_pickle=False
        )
        if not isinstance(saved, np.lib.npyio.NpzFile):
            raise ValueError("expected a NumPy archive")
        with saved:
            # NumPy exposes both "pooled" and "pooled.npy" as the same logical key.
            # A member without an NPY header can also return raw bytes.
            pooled = saved["pooled"] if saved.files.count("pooled") == 1 else None
    except (OSError, ValueError, EOFError, BadZipFile, RuntimeError, zlib.error, LZMAError) as exc:
        raise InvalidInputError(f"features_path is not a readable .npz: {exc}") from exc
    if (
        not isinstance(pooled, np.ndarray)
        or pooled.dtype != np.float32
        or pooled.ndim != 3
        or pooled.shape[0] != 1
        or pooled.shape[2] != IMAGE_FEATURES
        or pooled.shape[1] == 0
        or not np.all(np.isfinite(pooled))
    ):
        raise InvalidInputError("features_path needs one finite float32 pooled array (1, B, 2048)")
    return source, cast(NDArray[np.float32], pooled[0])


def _load(folder: Path) -> TextEncoder:
    from merlin_mlx.text_encoder import load_text_encoder

    try:
        return load_text_encoder(folder)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise asset_error(MODEL_ID, folder, error, TEXT_FILES) from error


def run(
    *,
    text: str | list[str],
    output_dir: str,
    features_path: str | None = None,
    weights_path: str | None = None,
    overwrite: bool = False,
) -> RunResult:
    """Embed report text and, given merlin features, score each text against each CT.

    Args:
        text: One report, finding or prompt, or a list of them. Each is lowercased,
            split into word and punctuation runs, and truncated to 1,024 tokens.
        output_dir: Directory outside the weights for text_embeddings.npz and text.json.
        features_path: Optional features.npz from the ``merlin`` model. Its pooled
            vectors are projected into the same space and compared with each text.
        weights_path: Converted text bundle directory. Omit to download on first use.
        overwrite: Allow replacement of existing output files.

    Returns:
        Absolute output paths, artifacts and the JSON report: token counts, any
        truncation and, with features_path, the cosine similarity of every scan
        and text.
    """
    texts, (source, pooled), targets = _prepare(text, features_path, output_dir, overwrite)
    folder = checkpoint(MODEL_ID, weights_path, TEXT_FILES)
    check_output(targets, folder, TEXT_FILES)
    encoder: TextEncoder | None = _load(folder)
    try:
        return _embed(texts, source, pooled, targets, folder, encoder)
    finally:
        encoder = None
        clear_mlx_cache()


def _prepare(
    text: object, features_path: str | None, output_dir: str, overwrite: bool
) -> tuple[list[str], tuple[Path | None, NDArray[np.float32] | None], dict[str, Path]]:
    texts = _texts(text)
    source, pooled = _pooled(features_path)
    targets = output_targets(
        output_dir, OUTPUT_NAMES, overwrite=overwrite, inputs=[] if source is None else [source]
    )
    return texts, (source, pooled), targets


class TextModel(Session["TextEncoder"]):
    """Reuse one text encoder across sequential calls. Each run owns its output files."""

    def __init__(self, *, weights_path: str | None = None) -> None:
        super().__init__(MODEL_ID, weights_path, _load, TEXT_FILES)

    def run(
        self,
        *,
        text: str | list[str],
        output_dir: str,
        features_path: str | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Use the same inputs and outputs as run(), with the cohort's fixed weights."""
        texts, (source, pooled), targets = _prepare(text, features_path, output_dir, overwrite)
        folder, encoder = self._prepare(targets)
        return _embed(texts, source, pooled, targets, folder, encoder)


def load_model(*, weights_path: str | None = None) -> TextModel:
    """Resolve the bundle now and load its encoder on the first valid call."""
    return TextModel(weights_path=weights_path)


def _embed(
    texts: list[str],
    source: Path | None,
    pooled: NDArray[np.float32] | None,
    targets: dict[str, Path],
    folder: Path,
    encoder: TextEncoder,
) -> RunResult:
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    try:
        encoding = encoder.encode(texts)
        image = None if pooled is None else encoder.project_image(mx.array(pooled))
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"Merlin text encoding failed: {error}") from error
    arrays = {"text": np.asarray(encoding.embeddings, dtype=np.float32)}
    if image is not None:
        arrays["image"] = np.asarray(image, dtype=np.float32)
        # Both sides have unit length, so the product is the cosine similarity.
        arrays["similarity"] = arrays["image"] @ arrays["text"].T
    layouts = {"text": "NC", "image": "BC", "similarity": "BN"}
    report: dict[str, object] = {
        "model": "merlin-mlx",
        "model_id": MODEL_ID,
        "backend": "mlx.gpu",
        "dtype": "float32",
        "weights_path": str(folder),
        "weights_revision": weights_revision(folder),
        "embeddings_path": published_path(targets["embeddings"]),
        "texts": len(texts),
        "tokens": list(encoding.tokens),
        "truncated": list(encoding.truncated),
        "max_tokens": encoder.profile.max_length,
        "arrays": {
            name: {"shape": list(value.shape), "layout": layouts[name]}
            for name, value in arrays.items()
        },
    }
    if source is not None:
        report["features_path"] = str(source)
        report["similarity"] = [[shortest(value) for value in row] for row in arrays["similarity"]]
    publish(
        {
            targets["embeddings"]: lambda path: write_arrays(path, arrays),
            targets["metadata"]: lambda path: write_json(path, report),
        }
    )
    return {
        "outputs": {role: str(path.resolve()) for role, path in targets.items()},
        "artifacts": {
            "embeddings": artifact(kind="feature_tensor", coordinate_space="not_applicable"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": report,
    }
