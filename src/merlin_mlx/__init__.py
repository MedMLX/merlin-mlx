"""Native MLX Merlin for CT: image features, report text and report generation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from merlin_mlx.encoder import ImageEncoder
    from merlin_mlx.medmlx import MerlinModel, load_model, run
    from merlin_mlx.report_generator import Quantize, ReportGenerator
    from merlin_mlx.text_encoder import TextEncoder

__all__ = [
    "MerlinModel",
    "load_encoder",
    "load_model",
    "load_report_generator",
    "load_text_encoder",
    "run",
]


def load_encoder(bundle: str | Path, *, prepare_for_reuse: bool = True) -> ImageEncoder:
    """Load a native image bundle when inference is requested."""
    from merlin_mlx.encoder import load_encoder as load

    return load(bundle, prepare_for_reuse=prepare_for_reuse)


def load_text_encoder(bundle: str | Path) -> TextEncoder:
    """Load a native text bundle when report encoding is requested."""
    from merlin_mlx.text_encoder import load_text_encoder as load

    return load(bundle)


def load_report_generator(
    bundle: str | Path,
    *,
    prepare_for_reuse: bool = True,
    quantize: Quantize | None = None,
) -> ReportGenerator:
    """Load a native report bundle when report generation is requested."""
    from merlin_mlx.report_generator import load_report_generator as load

    return load(bundle, prepare_for_reuse=prepare_for_reuse, quantize=quantize)


def __getattr__(name: str) -> object:
    """Keep MLX out of package and model discovery imports."""
    if name in {"run", "load_model", "MerlinModel"}:
        from merlin_mlx import medmlx

        return getattr(medmlx, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
