"""Verify Z3 SMT2 proof obligations for ``merlin-mlx``."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_PROOFS_DIR = Path(__file__).resolve().parent

_PROOFS: list[tuple[Path, int]] = [
    (_PROOFS_DIR / "prepare_geometry.smt2", 4),
    (_PROOFS_DIR / "prepare_intensity.smt2", 3),
    (_PROOFS_DIR / "encoder_shapes.smt2", 3),
    (_PROOFS_DIR / "runner_contracts.smt2", 2),
]


@pytest.mark.parametrize(
    ("proof", "checks"),
    _PROOFS,
    ids=[path.name for path, _ in _PROOFS],
)
def test_z3_proof_obligations(proof: Path, checks: int) -> None:
    """Verify each SMT2 proof file evaluates every assertion to ``unsat`` under Z3."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("install Z3 to run the formal proofs")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    results = [
        line for line in completed.stdout.splitlines() if line in {"unsat", "sat", "unknown"}
    ]
    assert results == ["unsat"] * checks, f"{proof.name}: {completed.stdout}"
