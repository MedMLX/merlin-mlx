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
from upstream_reference import build_reference

from merlin_mlx.convert import convert
from merlin_mlx.encoder import Encoding, Profile, load_encoder
from merlin_mlx.medmlx import run


def assert_features(actual: Encoding, expected: tuple[NDArray[np.float32], ...]) -> None:
    """Enforce the pooled and four-grid FP32 comparison contract at the encoder boundary."""
    assert len(actual.spatial) == 4 and len(expected) == 5
    for i, (value, wanted) in enumerate(
        zip((actual.pooled, *actual.spatial), expected, strict=True)
    ):
        assert value.dtype == mx.float32 and wanted.dtype == np.float32
        values = np.asarray(value, dtype=np.float32)
        assert values.shape == wanted.shape and np.isfinite(values).all()
        scale = float(np.max(np.abs(wanted)))
        absolute = 2e-5 if i == 0 else max(2e-5, 16 * float(np.finfo(np.float32).eps) * scale)
        np.testing.assert_allclose(values, wanted, rtol=2e-4, atol=absolute)
        if i:
            relative_l2 = np.linalg.norm((values.astype(np.float64) - wanted).ravel()) / max(
                float(np.linalg.norm(wanted.ravel())), np.finfo(np.float32).tiny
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
        wanted = cast(torch.Tensor, reference(image)).numpy()
    for handle in handles:
        handle.remove()
    native = load_encoder(bundle)
    baseline = native.encode(mx.array(image.numpy()))
    if selected := os.environ.get("MERLIN_PARITY_RECEIPT"):
        measurements: list[dict[str, object]] = []
        for actual, expected in zip(
            (baseline.pooled, *baseline.spatial), (wanted, *spatial), strict=True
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
    assert_features(baseline, (wanted, *spatial))
    edited = native.encode(
        mx.array(image.numpy()),
        intervention=lambda site, value: mx.zeros_like(value) if site == "layer4" else value,
    )
    np.testing.assert_array_equal(np.array(edited.pooled, dtype=np.float32), np.zeros(wanted.shape))
    np.testing.assert_array_equal(
        np.array(native.encode(mx.array(image.numpy())).pooled, dtype=np.float32),
        np.array(baseline.pooled, dtype=np.float32),
    )


def test_seeded_checkpoint_conversion_and_native_graph_match_reference(tmp_path: Path) -> None:
    torch.default_generator.manual_seed(19)
    profile = Profile((1, 1, 1, 1))
    reference = build_reference(profile.depths)
    with torch.no_grad():
        for module in reference.modules():
            if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                assert module.running_mean is not None
                assert module.running_var is not None
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 1.5)
                module.weight.uniform_(0.5, 1.5)
                module.bias.uniform_(-0.1, 0.1)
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
            "metadata": str(output / "features.json"),
        },
        "artifacts": {
            "features": artifact(kind="feature_tensor", coordinate_space="not_applicable"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": metadata,
    }
    with np.load(output / "features.npz", allow_pickle=False) as saved:
        assert set(saved.files) == {"pooled", *(f"stage.{i}" for i in range(4))}
        with torch.inference_mode():
            expected = cast(torch.Tensor, reference(image)).numpy()
        np.testing.assert_allclose(saved["pooled"], expected, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(not os.environ.get("MERLIN_CHECKPOINT"), reason="released weights not selected")
@pytest.mark.parametrize("seed, shape", [(23, (64, 64, 32)), (37, (48, 64, 40))])
def test_released_checkpoint_full_network_on_synthetic_volume(
    tmp_path: Path, seed: int, shape: tuple[int, int, int]
) -> None:
    torch.default_generator.manual_seed(seed)
    source = Path(os.environ["MERLIN_CHECKPOINT"])
    reference = build_reference(Profile().depths)
    state = cast(
        dict[str, torch.Tensor],
        torch.load(source, map_location="cpu", mmap=True, weights_only=True),
    )
    prefix = "encode_image.i3_resnet."
    image_state = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    reference.load_state_dict(image_state, strict=True)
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
            reference[key] for key in ("pooled", "stage.0", "stage.1", "stage.2", "stage.3")
        )
        assert_features(result, expected)
