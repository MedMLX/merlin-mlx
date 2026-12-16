"""Configuration, tensor shapes and labels for the FP32 backbone and classifier heads."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import cast

# Outputs of the two released classifiers: EHR phenotypes in the image-text
# checkpoint and chronic diseases in the five-year prediction checkpoint.
PHENOTYPE_COUNT = 1692
FIVE_YEAR_COUNT = 6


@dataclass(frozen=True)
class Profile:
    depths: tuple[int, ...] = (3, 8, 36, 3)
    classes: int = PHENOTYPE_COUNT

    def __post_init__(self) -> None:
        if len(self.depths) != 4 or any(type(d) is not int or d <= 0 for d in self.depths):
            raise ValueError("Merlin requires four positive bottleneck stage depths")
        if type(self.classes) is not int or self.classes <= 0:
            raise ValueError("Merlin requires a positive classifier output count")


DEFAULT_PROFILE = Profile()

# Upstream demo order of the five-year classifier outputs.
FIVE_YEAR_DISEASES = (
    ("CVD", "Cardiovascular disease"),
    ("IHD", "Ischemic heart disease"),
    ("HTN", "Hypertension"),
    ("DM", "Diabetes mellitus"),
    ("CKD", "Chronic kidney disease"),
    ("OST", "Osteoporosis"),
)


def classifier_shapes(profile: Profile) -> dict[str, tuple[int, ...]]:
    """Merlin's 1x1x1 classifier convolution on the pooled final stage, as a dense layer."""
    return {
        "classifier.weight": (profile.classes, 2048),
        "classifier.bias": (profile.classes,),
    }


@cache
def phenotype_labels() -> tuple[tuple[str, str], ...]:
    """Return (phecode, description) for each classifier output, in output order.

    ``phenotypes.csv`` is upstream ``documentation/phenotypes.csv``, unchanged; its
    row ``i`` names output ``i``. Phecodes stay strings ("8.5" and "8.50" differ).
    """
    with files("merlin_mlx").joinpath("phenotypes.csv").open(encoding="utf-8") as stream:
        header, *rows = csv.reader(stream)
    if header != ["phecode", "phecode_str"] or len(rows) != PHENOTYPE_COUNT:
        raise RuntimeError("merlin_mlx/phenotypes.csv does not match the 1,692-output classifier")
    return tuple((code, name) for code, name in rows)


def expected_shapes(profile: Profile) -> dict[str, tuple[int, ...]]:
    """Strict native weight contract: convolutions are OKDHW-I, channels last."""
    shapes: dict[str, tuple[int, ...]] = {"conv1.weight": (64, 3, 7, 7, 3)}

    def batchnorm(key: str, channels: int) -> None:
        for part in ("weight", "bias", "running_mean", "running_var"):
            shapes[f"{key}.{part}"] = (channels,)

    batchnorm("bn1", 64)
    previous = 64
    for stage, depth in enumerate(profile.depths, 1):
        width = 64 * 2 ** (stage - 1)
        output = 4 * width
        for block in range(depth):
            key = f"layer{stage}.{block}"
            shapes[f"{key}.conv1.weight"] = (width, 1, 1, 1, previous)
            shapes[f"{key}.conv2.weight"] = (width, 3, 3, 3, width)
            shapes[f"{key}.conv3.weight"] = (output, 1, 1, 1, width)
            batchnorm(f"{key}.bn1", width)
            batchnorm(f"{key}.bn2", width)
            batchnorm(f"{key}.bn3", output)
            if block == 0:
                shapes[f"{key}.downsample.0.weight"] = (output, 1, 1, 1, previous)
                batchnorm(f"{key}.downsample.1", output)
            previous = output
    return shapes


def read_json_object(path: Path, label: str) -> dict[str, object]:
    """Read unambiguous CT metadata or model settings before trusting any field."""
    def fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate field in {label}")
        return result

    def finite_number(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{label} contains a nonfinite number")
        return number

    raw: object = json.loads(
        path.read_text(),
        object_pairs_hook=fields,
        parse_float=finite_number,
        parse_constant=finite_number,
    )
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a {label} object")
    return cast(dict[str, object], raw)


def load_tokenizer_file[T](path: Path, from_file: Callable[[str], T]) -> T:
    """Translate the Rust tokenizer parser's untyped file errors at the binding boundary."""
    try:
        return from_file(str(path))
    except Exception as error:
        # tokenizers raises the base Exception for malformed tokenizer JSON.
        if type(error) is not Exception:
            raise
        raise ValueError(f"Cannot read {path.name}: {error}") from error


def read_profile(root: Path) -> Profile:
    """Validate the converted bundle's format, precision, axes, depths and classes."""
    config = read_json_object(root / "config.json", "Merlin image configuration")
    for field, expected in (
        ("format", "merlin-mlx-image-v1"),
        ("dtype", "float32"),
        ("input_layout", "B1HWD"),
    ):
        if config.get(field) != expected:
            raise ValueError(f"Merlin bundle {field} must be {expected!r}")
    depths = config.get("depths")
    if not isinstance(depths, list):
        raise ValueError("Merlin bundle depths must be an integer list")
    depths = cast(list[object], depths)
    if not all(type(item) is int for item in depths):
        raise ValueError("Merlin bundle depths must be an integer list")
    classes = config.get("classes")
    if type(classes) is not int:
        raise ValueError("Merlin bundle classes must be an integer")
    return Profile(tuple(cast(list[int], depths)), classes)
