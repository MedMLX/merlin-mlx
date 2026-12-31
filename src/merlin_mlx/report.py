"""Generate draft findings for each abdominal organ system from one CT."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import publish
from medmlx_core.outputs import artifact

from merlin_mlx._runner import (
    CT_INPUTS,
    Case,
    RunResult,
    Session,
    asset_error,
    base_metadata,
    check_output,
    checkpoint,
    clear_mlx_cache,
    read_case,
    validate_input,
    write_json,
)
from merlin_mlx.report_generator import (
    MAX_NEW_TOKENS,
    ORGAN_SYSTEMS,
    QUANTIZE_GROUP_SIZE,
    REPETITION_PENALTY,
    REPORT_FILES,
    REPORT_MODEL_ID,
    DecoderDtype,
    Quantize,
    Section,
    parse_quantize,
)

if TYPE_CHECKING:
    from merlin_mlx.report_generator import ReportGenerator

MODEL_ID = REPORT_MODEL_ID
MODEL: ModelDeclaration = {
    "id": MODEL_ID,
    "label": "Merlin report generation",
    "task": "report-generation",
    "run": "merlin_mlx.report:run",
    "cohort": "merlin_mlx.report:load_model",
    "validate_arguments": "merlin_mlx.report:validate_arguments",
    # All 13 organ systems for one 224x224x160 CT with load_model() and the FP16
    # decoder on an M5 Max.
    "peak_memory_gb": 15.2,
    "summary": (
        "Draft findings for 13 abdominal organ systems from a CT with Merlin's "
        "image encoder and RadLLaMA; FP16 decoder, or 8-bit with quantize."
    ),
    "input_requirements": CT_INPUTS,
    "example_arguments": {
        "input_path": "ct.nii.gz",
        "metadata_path": "ct.json",
        "output_dir": "merlin_report_out",
    },
}

# ``run`` returns the ``report`` and ``metadata`` roles.
OUTPUT_NAMES = {"report": "report.txt", "metadata": "report.json"}


def _systems(organ_systems: object) -> tuple[str, ...]:
    """Accept None for all 13 organ systems, or a nonempty list of distinct names."""
    if organ_systems is None:
        return ORGAN_SYSTEMS
    if not isinstance(organ_systems, list) or not organ_systems:
        raise InvalidInputError("organ_systems must be a nonempty list of organ-system names")
    names = cast(list[object], organ_systems)
    if not all(isinstance(name, str) and name in ORGAN_SYSTEMS for name in names):
        raise InvalidInputError(f"organ_systems must be chosen from: {', '.join(ORGAN_SYSTEMS)}")
    if len(set(names)) != len(names):
        raise InvalidInputError("organ_systems must not repeat a name")
    return tuple(cast(list[str], names))


def validate_arguments(
    *,
    input_path: str,
    metadata_path: str | None = None,
    organ_systems: object = None,
    quantize: Quantize | None = None,
    **_: object,
) -> None:
    """Check the report options before any file is read or weights are downloaded."""
    _systems(organ_systems)
    parse_quantize(quantize)
    validate_input(input_path, metadata_path)


def run(
    *,
    input_path: str,
    output_dir: str,
    metadata_path: str | None = None,
    organ_systems: list[str] | None = None,
    weights_path: str | None = None,
    overwrite: bool = False,
    quantize: Quantize | None = None,
) -> RunResult:
    """Generate one findings section per organ system for each scan.

    Args:
        input_path: Scalar 3D .nii or .nii.gz in HU, or a prepared float32 .npy in
            (B, 1, H, W, D) order with HU -1000 to 1000 scaled to 0 to 1.
        output_dir: Directory outside the weights for report.txt and report.json.
        metadata_path: Required only for NIfTI. JSON must establish CT, HU and mm
            (the header can establish mm). See merlin_mlx.prepare.prepare.
        organ_systems: Sections to generate, in order. Omit for all 13:
            lower thorax, liver, gallbladder, spleen, pancreas, adrenal glands,
            kidneys, bowel, peritoneum, pelvic, circulatory, lymph nodes and
            musculoskeletal.
        weights_path: Converted report bundle directory. Omit to download on first use.
        overwrite: Allow replacement of existing outputs.
        quantize: "8bit" stores RadLLaMA's layer weights as 8-bit affine integers in
            groups of 64, which lowers peak memory and can change the text; omit for
            the bundle's FP16 decoder.

    Returns:
        The report and metadata paths, their artifacts and the JSON report: per
        scan, each organ system's text, its generated token count and why it
        stopped, with the decoding settings and, for NIfTI, the transforms
        applied in memory.
    """
    systems = _systems(organ_systems)
    parse_quantize(quantize)
    case = read_case(input_path, metadata_path, output_dir, overwrite, OUTPUT_NAMES)
    folder = checkpoint(MODEL_ID, weights_path, REPORT_FILES)
    check_output(case.targets, folder, REPORT_FILES)
    return _report_one_shot(case, folder, systems, quantize=quantize)


def _load(folder: Path, *, quantize: Quantize | None) -> ReportGenerator:
    from merlin_mlx.report_generator import load_report_generator

    # The packed reusable backbone adds about 0.9 GB to save about 45 ms per CT;
    # beside the 13.5 GB decoder, the memory matters more.
    try:
        return load_report_generator(folder, prepare_for_reuse=False, quantize=quantize)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise asset_error(MODEL_ID, folder, error, REPORT_FILES) from error


class ReportModel(Session["ReportGenerator"]):
    """Reuse one generator across sequential cases. Each run owns its output files."""

    def __init__(
        self, *, weights_path: str | None = None, quantize: Quantize | None = None
    ) -> None:
        parse_quantize(quantize)
        self._quantize: Quantize | None = quantize
        super().__init__(
            MODEL_ID,
            weights_path,
            lambda folder: _load(folder, quantize=quantize),
            REPORT_FILES,
        )

    def run(
        self,
        *,
        input_path: str,
        output_dir: str,
        metadata_path: str | None = None,
        organ_systems: list[str] | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Use the same inputs and outputs as run(), with the cohort's fixed weights."""
        systems = _systems(organ_systems)
        case = read_case(input_path, metadata_path, output_dir, overwrite, OUTPUT_NAMES)
        folder, generator = self._prepare(case.targets)
        return _report(case, folder, generator, systems, quantize=self._quantize)


def load_model(*, weights_path: str | None = None, quantize: Quantize | None = None) -> ReportModel:
    """Resolve the bundle now and load the generator on the first valid case."""
    return ReportModel(weights_path=weights_path, quantize=quantize)


def _report_one_shot(
    case: Case, folder: Path, systems: tuple[str, ...], *, quantize: Quantize | None
) -> RunResult:
    from medmlx_core.runtime import import_mlx

    from merlin_mlx.report_generator import run_report_bundle

    mx = import_mlx()
    try:
        scans, precision = run_report_bundle(
            folder, mx.array(case.data), systems, quantize=quantize
        )
    except ModelExecutionError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise asset_error(MODEL_ID, folder, error, REPORT_FILES) from error
    finally:
        clear_mlx_cache()
    return _publish_report(case, folder, scans, precision, quantize=quantize)


def _report(
    case: Case,
    folder: Path,
    generator: ReportGenerator,
    systems: tuple[str, ...],
    *,
    quantize: Quantize | None = None,
) -> RunResult:
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    try:
        scans = generator.generate(mx.array(case.data), systems)
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"Merlin report generation failed: {error}") from error
    return _publish_report(case, folder, scans, generator.precision, quantize=quantize)


def _publish_report(
    case: Case,
    folder: Path,
    scans: list[list[Section]],
    precision: DecoderDtype,
    *,
    quantize: Quantize | None,
) -> RunResult:
    details = base_metadata(MODEL_ID, case, folder) | {
        "decoder_dtype": precision,
        "quantize": quantize,
        "quantize_group_size": None if quantize is None else QUANTIZE_GROUP_SIZE,
        "decoding": {
            "strategy": "greedy",
            "repetition_penalty": REPETITION_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "reports": [
            [
                {
                    "organ_system": section.organ_system,
                    "text": section.text,
                    "tokens": len(section.tokens),
                    "stop": section.stop,
                }
                for section in sections
            ]
            for sections in scans
        ],
    }
    if case.preparation is not None:
        details["preparation"] = case.preparation
    text = "\n\n".join(
        "\n".join(section.text.strip() for section in sections) for sections in scans
    )
    targets = case.targets

    def write_report(path: Path) -> None:
        path.write_text(text + "\n")

    publish(
        {
            targets["report"]: write_report,
            targets["metadata"]: lambda path: write_json(path, details),
        }
    )
    return {
        "outputs": {role: str(path.resolve()) for role, path in targets.items()},
        "artifacts": {
            "report": artifact(kind="report", coordinate_space="not_applicable"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": details,
    }
