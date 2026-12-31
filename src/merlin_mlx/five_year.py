"""Predict the five-year onset of six chronic diseases from one abdominal CT."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.files import publish
from medmlx_core.outputs import artifact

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
    read_case,
    shortest,
    validate_input,
    write_json,
)
from merlin_mlx.bundle import FIVE_YEAR_COUNT, FIVE_YEAR_DISEASES

if TYPE_CHECKING:
    from merlin_mlx.encoder import ImageEncoder

MODEL_ID = "merlin-five-year"
MODEL: ModelDeclaration = {
    "id": MODEL_ID,
    "label": "Merlin five-year disease risk",
    "task": "feature-extraction",
    "run": "merlin_mlx.five_year:run",
    "cohort": "merlin_mlx.five_year:load_model",
    "validate_arguments": "merlin_mlx.five_year:validate_arguments",
    # Peak across sequential NIfTI cases with a shared encoder on an M5 Max.
    "peak_memory_gb": 1.9,
    "summary": (
        "Probabilities that six chronic diseases are diagnosed within five years "
        "of an abdominal CT."
    ),
    "input_requirements": CT_INPUTS,
    "example_arguments": {
        "input_path": "ct.nii.gz",
        "metadata_path": "ct.json",
        "output_dir": "merlin_five_year_out",
    },
}

# ``run`` returns the ``predictions`` role.
OUTPUT_NAMES = {"predictions": "predictions.json"}


def validate_arguments(
    *,
    input_path: str,
    metadata_path: str | None = None,
    **_: object,
) -> None:
    """Check input suffix and NIfTI metadata requirement without reading files."""
    validate_input(input_path, metadata_path)


def run(
    *,
    input_path: str,
    output_dir: str,
    metadata_path: str | None = None,
    weights_path: str | None = None,
    overwrite: bool = False,
) -> RunResult:
    """Predict five-year disease onset from one CT or prepared tensor.

    Args:
        input_path: Scalar 3D .nii or .nii.gz in HU, or a prepared float32 .npy in
            (B, 1, H, W, D) order with HU -1000 to 1000 scaled to 0 to 1.
        output_dir: Directory outside the weights for predictions.json.
        metadata_path: Required only for NIfTI. JSON must establish CT, HU and mm
            (the header can establish mm). See merlin_mlx.prepare.prepare.
        weights_path: Converted five-year bundle directory. Omit to download on first use.
        overwrite: Allow replacement of an existing predictions.json.

    Returns:
        The predictions path, its artifact and the JSON report: one independent
        probability per disease and scan, in upstream order, and, for NIfTI, the
        transforms applied in memory.
    """
    case = read_case(input_path, metadata_path, output_dir, overwrite, OUTPUT_NAMES)
    folder = checkpoint(MODEL_ID, weights_path)
    check_output(case.targets, folder)
    encoder: ImageEncoder | None = load(MODEL_ID, folder, FIVE_YEAR_COUNT, reuse=False)
    try:
        return _predict(case, folder, encoder)
    finally:
        encoder = None
        clear_mlx_cache()


class FiveYearModel(Session["ImageEncoder"]):
    """Reuse one encoder across sequential cases. Each run owns its output file."""

    def __init__(self, *, weights_path: str | None = None) -> None:
        super().__init__(
            MODEL_ID,
            weights_path,
            lambda folder: load(MODEL_ID, folder, FIVE_YEAR_COUNT, reuse=True),
        )

    def run(
        self,
        *,
        input_path: str,
        output_dir: str,
        metadata_path: str | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Use the same inputs and outputs as run(), with the cohort's fixed weights."""
        case = read_case(input_path, metadata_path, output_dir, overwrite, OUTPUT_NAMES)
        folder, encoder = self._prepare(case.targets)
        return _predict(case, folder, encoder)


def load_model(*, weights_path: str | None = None) -> FiveYearModel:
    """Resolve the bundle now and initialize its encoder on the first valid case."""
    return FiveYearModel(weights_path=weights_path)


def _predict(case: Case, folder: Path, encoder: ImageEncoder) -> RunResult:
    result = encode(encoder, case, include_spatial=False)
    probabilities = np.asarray(result.probabilities, dtype=np.float32)
    target = case.targets["predictions"]
    report = base_metadata(MODEL_ID, case, folder) | {
        "horizon_years": 5,
        "predictions": [
            [
                {"code": code, "disease": name, "probability": shortest(value)}
                for (code, name), value in zip(FIVE_YEAR_DISEASES, row, strict=True)
            ]
            for row in probabilities
        ],
    }
    if case.preparation is not None:
        report["preparation"] = case.preparation
    publish({target: lambda path: write_json(path, report)})
    return {
        "outputs": {"predictions": str(target.resolve())},
        "artifacts": {
            "predictions": artifact(kind="class_label", coordinate_space="not_applicable"),
        },
        "details": report,
    }
