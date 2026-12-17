import csv
import json
import os
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
import torch
from medmlx_core.outputs import artifact
from numpy.typing import NDArray
from upstream_reference import build_reference, randomize_batch_norm, run_reference

from merlin_mlx import five_year
from merlin_mlx.bundle import FIVE_YEAR_COUNT, FIVE_YEAR_DISEASES, PHENOTYPE_COUNT, phenotype_labels
from merlin_mlx.convert import convert
from merlin_mlx.encoder import Encoding, Profile, load_encoder
from merlin_mlx.medmlx import run


def assert_features(actual: Encoding, expected: tuple[NDArray[np.float32], ...]) -> None:
    """Enforce the FP32 comparison contract for pooled, four grids and probabilities."""
    assert len(actual.spatial) == 4 and len(expected) == 6
    outputs = (actual.pooled, *actual.spatial, actual.probabilities)
    for i, (value, wanted) in enumerate(zip(outputs, expected, strict=True)):
        assert value.dtype == mx.float32 and wanted.dtype == np.float32
        values = np.asarray(value, dtype=np.float32)
        assert values.shape == wanted.shape and np.isfinite(values).all()
        grid = 0 < i < 5
        scale = float(np.max(np.abs(wanted)))
        absolute = max(2e-5, 16 * float(np.finfo(np.float32).eps) * scale) if grid else 2e-5
        np.testing.assert_allclose(values, wanted, rtol=2e-4, atol=absolute)
        if grid:
            reference64 = wanted.astype(np.float64)
            relative_l2 = np.linalg.norm((values - reference64).ravel()) / max(
                float(np.linalg.norm(reference64.ravel())), np.finfo(np.float32).tiny
            )
            assert relative_l2 < 1e-5


def compare(reference: torch.nn.Module, bundle: Path, image: torch.Tensor) -> None:
    spatial: list[NDArray[np.float32]] = []

    def capture(module: object, args: object, output: torch.Tensor) -> None:
        spatial.append(np.asarray(output.detach().permute(0, 2, 3, 4, 1).numpy(), dtype=np.float32))

    handles = [
        reference.get_submodule(f"layer{i}").register_forward_hook(capture) for i in range(1, 5)
    ]
    with torch.inference_mode():
        pooled, classified = run_reference(reference, image)
    wanted, probabilities = pooled.numpy(), classified.numpy()
    for handle in handles:
        handle.remove()
    native = load_encoder(bundle)
    baseline = native.encode(mx.array(image.numpy()))
    if selected := os.environ.get("MERLIN_PARITY_RECEIPT"):
        measurements: list[dict[str, object]] = []
        for actual, expected in zip(
            (baseline.pooled, *baseline.spatial, baseline.probabilities),
            (wanted, *spatial, probabilities),
            strict=True,
        ):
            values = np.asarray(actual, dtype=np.float32)
            difference = values - expected
            measurements.append(
                {
                    "shape": values.shape,
                    "max_abs": float(np.max(np.abs(difference))),
                    "normalized_l2": float(
                        np.linalg.norm(difference.ravel()) / np.linalg.norm(expected.ravel())
                    ),
                }
            )
        receipt = Path(selected)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(
            json.dumps(
                {
                    "input_shape": list(image.shape),
                    "dtype": "float32",
                    "backend": "mlx.gpu",
                    "reference": "torch.cpu",
                    "measurements": measurements,
                },
                indent=2,
            )
            + "\n"
        )
    assert baseline.pooled.shape == (1, image.shape[0], 2048)
    assert_features(baseline, (wanted, *spatial, probabilities))
    compact = native.encode(mx.array(image.numpy()), include_spatial=False)
    assert compact.spatial == ()
    for actual, expected in (
        (compact.pooled, baseline.pooled), (compact.probabilities, baseline.probabilities),
        (native.grid(mx.array(image.numpy())), baseline.spatial[-1]),
    ):
        np.testing.assert_array_equal(
            np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32)
        )
    edited = native.encode(
        mx.array(image.numpy()),
        intervention=lambda site, value: mx.zeros_like(value) if site == "layer4" else value,
    )
    np.testing.assert_array_equal(np.array(edited.pooled, dtype=np.float32), np.zeros(wanted.shape))
    np.testing.assert_array_equal(
        np.array(native.encode(mx.array(image.numpy())).pooled, dtype=np.float32),
        np.array(baseline.pooled, dtype=np.float32),
    )


def seeded_reference(classes: int) -> torch.nn.Module:
    """Small pinned reference with nontrivial batch-norm statistics."""
    reference = build_reference((1, 1, 1, 1), classes)
    randomize_batch_norm(reference)
    return reference


def test_seeded_checkpoint_conversion_and_native_graph_match_reference(tmp_path: Path) -> None:
    torch.default_generator.manual_seed(19)
    profile = Profile((1, 1, 1, 1))
    reference = seeded_reference(PHENOTYPE_COUNT)
    source, bundle = tmp_path / "seeded.pt", tmp_path / "native"
    torch.save(
        {f"encode_image.i3_resnet.{k}": v for k, v in reference.state_dict().items()}, source
    )
    convert(source, bundle, profile)
    image = torch.randn(1, 1, 20, 22, 24)
    compare(reference, bundle, image)
    source, output = tmp_path / "input.npy", tmp_path / "output"
    np.save(source, image.numpy(), allow_pickle=False)
    result = run(input_path=str(source), weights_path=str(bundle), output_dir=str(output))
    metadata = json.loads((output / "features.json").read_text())
    assert result == {
        "outputs": {
            "features": str(output / "features.npz"),
            "phenotypes": str(output / "phenotypes.csv"),
            "metadata": str(output / "features.json"),
        },
        "artifacts": {
            "features": artifact(kind="feature_tensor", coordinate_space="not_applicable"),
            "phenotypes": artifact(kind="class_label", coordinate_space="not_applicable"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": metadata,
    }
    with torch.inference_mode():
        pooled, phenotypes = (value.numpy() for value in run_reference(reference, image))
    with np.load(output / "features.npz", allow_pickle=False) as saved:
        assert set(saved.files) == {"pooled", *(f"stage.{i}" for i in range(4))}
        np.testing.assert_allclose(saved["pooled"], pooled, rtol=2e-4, atol=2e-5)
    # Each CSV row must carry the upstream label for the output it reports.
    with (output / "phenotypes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = phenotype_labels()
    order = {code: index for index, (code, _name) in enumerate(labels)}
    assert len(rows) == len(labels) == len(order)
    indices = [order[row["phecode"]] for row in rows]
    assert [row["phenotype"] for row in rows] == [labels[i][1] for i in indices]
    saved_probabilities = np.array([float(row["probability"]) for row in rows], np.float32)
    assert np.all(np.diff(saved_probabilities) <= 0)
    np.testing.assert_allclose(saved_probabilities, phenotypes[0, indices], rtol=2e-4, atol=2e-5)
    assert metadata["top_phenotypes"][0][0]["phecode"] == rows[0]["phecode"]


def test_seeded_five_year_checkpoint_and_runner_match_reference(tmp_path: Path) -> None:
    torch.default_generator.manual_seed(29)
    reference = seeded_reference(FIVE_YEAR_COUNT)
    source, bundle = tmp_path / "five-year.pt", tmp_path / "native"
    # Upstream saves this checkpoint as the bare image-tower state dictionary.
    torch.save(reference.state_dict(), source)
    convert(source, bundle, Profile((1, 1, 1, 1)))
    image = torch.randn(2, 1, 20, 22, 24)
    compare(reference, bundle, image)
    source, output = tmp_path / "input.npy", tmp_path / "output"
    np.save(source, image.numpy(), allow_pickle=False)
    result = five_year.run(input_path=str(source), weights_path=str(bundle), output_dir=str(output))
    report = json.loads((output / "predictions.json").read_text())
    assert result == {
        "outputs": {"predictions": str(output / "predictions.json")},
        "artifacts": {
            "predictions": artifact(kind="class_label", coordinate_space="not_applicable"),
        },
        "details": report,
    }
    with torch.inference_mode():
        expected = run_reference(reference, image)[1].numpy()
    rows = cast(list[list[dict[str, object]]], report["predictions"])
    assert [[(p["code"], p["disease"]) for p in row] for row in rows] == [
        list(FIVE_YEAR_DISEASES)
    ] * 2
    saved = np.array([[p["probability"] for p in row] for row in rows], np.float32)
    np.testing.assert_allclose(saved, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize(
    "variable, classes",
    [("MERLIN_CHECKPOINT", PHENOTYPE_COUNT), ("MERLIN_FIVE_YEAR_CHECKPOINT", FIVE_YEAR_COUNT)],
)
@pytest.mark.parametrize("seed, shape", [(23, (64, 64, 32)), (37, (48, 64, 40))])
def test_released_checkpoint_full_network_on_synthetic_volume(
    tmp_path: Path, variable: str, classes: int, seed: int, shape: tuple[int, int, int]
) -> None:
    selected = os.environ.get(variable)
    if not selected:
        pytest.skip(f"{variable} not set to a released checkpoint")
    torch.default_generator.manual_seed(seed)
    source = Path(selected)
    reference = build_reference(Profile().depths, classes)
    state = cast(
        dict[str, torch.Tensor],
        torch.load(source, map_location="cpu", mmap=True, weights_only=True),
    )
    prefix = "encode_image.i3_resnet."
    if classes == PHENOTYPE_COUNT:
        state = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    reference.load_state_dict(state, strict=True)
    bundle = tmp_path / "released-native"
    convert(source, bundle)
    compare(reference, bundle, torch.randn(1, 1, *shape))


@pytest.mark.skipif(
    not (os.environ.get("MERLIN_BUNDLE") and os.environ.get("MERLIN_REAL_REFERENCE")),
    reason="released bundle and pinned real CT reference captures not selected",
)
@pytest.mark.parametrize("case", ["s0310", "s1366", "s0250", "batch2", "crop64", "crop48"])
def test_released_features_match_real_ct_reference(case: str) -> None:
    """Protect real-input FP32 agreement, including the sensitive first-layer reduction."""
    root = Path(os.environ["MERLIN_REAL_REFERENCE"])
    image = np.load(root / f"{case}.npy", allow_pickle=False)
    result = load_encoder(Path(os.environ["MERLIN_BUNDLE"])).encode(mx.array(image))
    assert result.pooled.shape == (1, image.shape[0], 2048)
    with np.load(root / f"{case}.npz", allow_pickle=False) as reference:
        expected = tuple(
            reference[key]
            for key in ("pooled", "stage.0", "stage.1", "stage.2", "stage.3", "phenotypes")
        )
        assert_features(result, expected)


@pytest.mark.parametrize("case", ["drift", "incomplete"])
def test_qualification_refuses_bad_second_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Exercise the comparison CLI with controlled encoder outputs and real NumPy archives."""
    import runpy
    import sys

    import merlin_mlx

    class Encoder:
        def encode(self, values: mx.array) -> Encoding:
            return Encoding(pooled=values, spatial=(values,) * 4, probabilities=values)

    def load(path: Path) -> Encoder:
        return Encoder()

    monkeypatch.setattr(merlin_mlx, "load_encoder", load)
    for name in ("crop48", "crop64"):
        values = np.array([2e19], np.float32)
        np.save(tmp_path / f"{name}.npy", values, allow_pickle=False)
        grids = {f"stage.{i}": values for i in range(4)}
        if name == "crop64":
            if case == "incomplete":
                del grids["stage.3"]
            else:
                # Within elementwise tolerance but outside the normalized L2 limit.
                grids["stage.3"] = values * np.float32(1.0001)
        np.savez(
            tmp_path / f"{name}.npz", pooled=values, phenotypes=values, allow_pickle=False, **grids
        )

    command = Path(__file__).resolve().parents[1] / "tools" / "qualify.py"
    report = tmp_path / "metrics.json"
    argv = [str(command), "compare", "--weights", str(tmp_path), "--reference", str(tmp_path)]
    argv += ["--output", str(report), "--cases", "crop48", "crop64"]
    monkeypatch.setattr(sys, "argv", argv)
    reason = "missing reference" if case == "incomplete" else "Numerical qualification failed"
    with pytest.raises(SystemExit, match=reason):
        runpy.run_path(str(command), run_name="__main__")
    if case == "incomplete":
        assert not report.exists()
    else:
        failed = json.loads(report.read_text())["crop64"]["stage.3"]
        assert not failed["passed"] and failed["normalized_l2"] > 1e-5


def test_converter_rejects_negative_batchnorm_variance(tmp_path: Path) -> None:
    state = seeded_reference(FIVE_YEAR_COUNT).state_dict()
    state["bn1.running_var"][0] = -5e-6
    source, destination = tmp_path / "source.pt", tmp_path / "weights"
    torch.save(state, source)
    with pytest.raises(ValueError, match="variance"):
        convert(source, destination, Profile((1, 1, 1, 1), FIVE_YEAR_COUNT))
    assert not destination.exists()
