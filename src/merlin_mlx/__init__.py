"""Native MLX Merlin image encoder for CT volumes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from merlin_mlx.encoder import ImageEncoder
    from merlin_mlx.medmlx import MerlinModel, load_model, run

__all__ = ["MerlinModel", "load_encoder", "load_model", "run"]


def load_encoder(bundle: str | Path, *, prepare_for_reuse: bool = True) -> ImageEncoder:
    """Load a native image bundle when inference is requested."""
    from merlin_mlx.encoder import load_encoder as load

    return load(bundle, prepare_for_reuse=prepare_for_reuse)


def __getattr__(name: str) -> object:
    """Keep MLX out of package and model discovery imports."""
    if name in {"run", "load_model", "MerlinModel"}:
        from merlin_mlx import medmlx

        return getattr(medmlx, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
