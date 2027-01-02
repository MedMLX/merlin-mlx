"""Run Merlin on a CT volume or prepared tensor, alone or with a shared encoder."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import publish
from medmlx_core.outputs import artifact
from numpy.typing import NDArray

from merlin_mlx._runner import (
    CT_INPUTS,
    Case,
    RunResult,
    Session,
    base_metadata,
    check_output,
    checkpoint,
    clear_mlx_cache,
    encode,
    load,
    published_path,
    read_case,
    shortest,
    validate_input,
    write_arrays,
    write_json,
)
from merlin_mlx.bundle import PHENOTYPE_COUNT, phenotype_labels

if TYPE_CHECKING:
    from merlin_mlx.encoder import ImageEncoder

MODEL_ID = "merlin"
MODEL: ModelDeclaration = {
    "id": MODEL_ID,
    "label": "Merlin 3D image encoder",
    "task": "feature-extraction",
    "run": "merlin_mlx.medmlx:run",
    "cohort": "merlin_mlx.medmlx:load_model",
    "validate_arguments": "merlin_mlx.medmlx:validate_arguments",
    # Peak across sequential NIfTI cases with a shared encoder on an M5 Max.
    "peak_memory_gb": 1.9,
    "summary": (
        "Extract features from 3D abdominal CT scans in NIfTI or prepared tensors. "
        "Each scan yields a 2,048-dimensional embedding, 1,692 phenotype probabilities "
        "and optional spatial grids."
    ),
    "input_requirements": CT_INPUTS,
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "metadata_path": "ct.json",
        "output_dir": "merlin_out",
    },
}

# ``run`` returns the ``features``, ``phenotypes`` and ``metadata`` roles.
type Selection = Literal["all", "pooled"]

OUTPUT_NAMES = {
    "features": "features.npz",
    "phenotypes": "phenotypes.csv",
    "metadata": "features.json",
}
# Highest-probability phenotypes per scan copied into the JSON report.
TOP_PHENOTYPES = 5


def _validate_selection(output_selection: object) -> None:
    if output_selection not in ("all", "pooled"):
        raise InvalidInputError("output_selection must be 'all' or 'pooled'")


def validate_arguments(
    *,
    image_path: str,
    metadata_path: str | None = None,
    output_selection: object = "all",
    **_: object,
) -> None:
    """Check Merlin encoder options and input pairing without reading files."""
    _validate_selection(output_selection)
    validate_input(image_path, metadata_path)


def _case(
    image_path: str,
    metadata_path: str | None,
    output_dir: str,
    overwrite: bool,
    output_selection: Selection,
) -> Case:
    _validate_selection(output_selection)
    return read_case(image_path, metadata_path, output_dir, overwrite, OUTPUT_NAMES)


def run(
    *,
    image_path: str,
    output_dir: str,
    metadata_path: str | None = None,
    weights_path: str | None = None,
    overwrite: bool = False,
    output_selection: Literal["all", "pooled"] = "all",
) -> RunResult:
    """Extract features and phenotype probabilities from one CT or prepared tensor.

    Args:
        image_path: Scalar 3D .nii or .nii.gz in HU, or a prepared float32 .npy in
            (B, 1, H, W, D) order with HU -1000 to 1000 scaled to 0 to 1.
        output_dir: Directory outside the weights for features.npz, phenotypes.csv and
            features.json.
        metadata_path: Required only for NIfTI. JSON must establish CT, HU and mm
            (the header can establish mm). See merlin_mlx.prepare.prepare.
        weights_path: Converted bundle directory. Omit to download on first use.
        overwrite: Allow replacement of existing output files.
        output_selection: Save the pooled vector and four grids ("all") or just "pooled".
            Phenotype probabilities are written either way.

    Returns:
        Absolute output paths, artifacts and the JSON report, including grid layouts,
        the top phenotypes and, for NIfTI, the transforms applied in memory.
    """
    case = _case(image_path, metadata_path, output_dir, overwrite, output_selection)
    folder = checkpoint(MODEL_ID, weights_path)
    check_output(case.targets, folder)
    encoder: ImageEncoder | None = load(MODEL_ID, folder, PHENOTYPE_COUNT, reuse=False)
    try:
        return _extract(case, output_selection, folder, encoder)
    finally:
        encoder = None
        clear_mlx_cache()


class MerlinModel(Session["ImageEncoder"]):
    """Reuse one encoder across sequential cases. Each run owns its output files."""

    def __init__(self, *, weights_path: str | None = None) -> None:
        super().__init__(
            MODEL_ID,
            weights_path,
            lambda folder: load(MODEL_ID, folder, PHENOTYPE_COUNT, reuse=True),
        )

    def run(
        self,
        *,
        image_path: str,
        output_dir: str,
        metadata_path: str | None = None,
        overwrite: bool = False,
        output_selection: Literal["all", "pooled"] = "all",
    ) -> RunResult:
        """Use the same inputs and outputs as run(), with the cohort's fixed weights."""
        case = _case(image_path, metadata_path, output_dir, overwrite, output_selection)
        folder, encoder = self._prepare(case.targets)
        return _extract(case, output_selection, folder, encoder)


def load_model(*, weights_path: str | None = None) -> MerlinModel:
    """Resolve the bundle now and initialize its encoder on the first valid case."""
    return MerlinModel(weights_path=weights_path)


def _extract(case: Case, selection: Selection, folder: Path, encoder: ImageEncoder) -> RunResult:
    result = encode(encoder, case, include_spatial=selection == "all")
    labels = phenotype_labels()
    features, phenotypes, record = (case.targets[role] for role in OUTPUT_NAMES)
    arrays = {"pooled": np.asarray(result.pooled, dtype=np.float32)}
    probabilities = np.asarray(result.probabilities, dtype=np.float32)
    ranked = np.argsort(-probabilities, axis=1, kind="stable")
    semantics = {"pooled": "Unnormalized final-stage spatial mean with upstream leading axis"}
    if selection == "all":
        arrays.update(
            {
                f"stage.{i}": np.asarray(value, dtype=np.float32)
                for i, value in enumerate(result.spatial)
            }
        )
        semantics["stage.0-stage.3"] = "Post-ReLU layer1-layer4 grids; no physical-space mapping"
    metadata = base_metadata(MODEL_ID, case, folder) | {
        "features_path": published_path(features),
        "phenotypes_path": published_path(phenotypes),
        "arrays": {
            name: {"shape": list(value.shape), "layout": "1BC" if name == "pooled" else "BDHWC"}
            for name, value in arrays.items()
        },
        "feature_semantics": semantics,
        "output_selection": selection,
        "top_phenotypes": [
            [
                {
                    "phecode": labels[index][0],
                    "phenotype": labels[index][1],
                    "probability": shortest(row[index]),
                }
                for index in map(int, order[:TOP_PHENOTYPES])
            ]
            for row, order in zip(probabilities, ranked, strict=True)
        ],
    }
    if case.preparation is not None:
        metadata["preparation"] = case.preparation
    publish(
        {
            features: lambda path: write_arrays(path, arrays),
            phenotypes: lambda path: _write_phenotypes(path, probabilities, ranked),
            record: lambda path: write_json(path, metadata),
        }
    )
    return {
        "outputs": {role: str(path.resolve()) for role, path in case.targets.items()},
        "artifacts": {
            "features": artifact(kind="feature_tensor", coordinate_space="not_applicable"),
            "phenotypes": artifact(kind="class_label", coordinate_space="not_applicable"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": metadata,
    }


def _write_phenotypes(
    path: Path, probabilities: NDArray[np.float32], ranked: NDArray[np.intp]
) -> None:
    """Write every phenotype per scan, most probable first, at full float32 precision."""
    labels = phenotype_labels()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("batch", "phecode", "phenotype", "probability"))
        for batch, (row, order) in enumerate(zip(probabilities, ranked, strict=True)):
            for index in map(int, order):
                code, name = labels[index]
                value = np.format_float_positional(row[index], unique=True, trim="-")
                writer.writerow((batch, code, name, value))
