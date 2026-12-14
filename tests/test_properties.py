"""Property-based tests for CT preparation, stem/encoder invariants, and runner contracts."""

from __future__ import annotations

import importlib
import json
import weakref
from collections.abc import Callable
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime
from numpy.typing import NDArray

import merlin_mlx
from merlin_mlx._stem import prepare_stem_weight, stem_convolution
from merlin_mlx.bundle import DEFAULT_PROFILE, Profile, expected_shapes
from merlin_mlx.encoder import Encoding, ImageEncoder
from merlin_mlx.medmlx import run
from merlin_mlx.prepare import SHAPE, pad_and_center_crop, prepare

_AXIS_ORDERS = list(permutations((0, 1, 2)))


def _make_stub_weights(profile: Profile, seed: int) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    weights: dict[str, mx.array] = {}
    for name, shape in expected_shapes(profile).items():
        if name.endswith(".running_var") or (name.endswith(".weight") and len(shape) == 1):
            arr = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)
        elif len(shape) == 5:
            fan_in = int(np.prod(shape[1:]))
            arr = (rng.standard_normal(shape) / np.sqrt(max(1, fan_in))).astype(np.float32)
        else:
            arr = rng.uniform(-0.1, 0.1, size=shape).astype(np.float32)
        weights[name] = mx.array(arr)
    return weights


@pytest.mark.parametrize("reuse", [False, True])
def test_last_encoder_reference_releases_weights_between_cases(reuse: bool) -> None:
    """Repeated CT runs must not depend on the cyclic collector for checkpoint release."""
    profile = Profile((1, 1, 1, 1))
    encoder = ImageEncoder(_make_stub_weights(profile, 0), profile, prepare_for_reuse=reuse)
    weight = weakref.ref(encoder.weights["conv1.weight"])
    del encoder
    assert weight() is None


def _stem_reference(x: NDArray[np.float32], w: NDArray[np.float32]) -> NDArray[np.float64]:
    batch, depth, height, width, _ = x.shape
    out_h, out_w = (height + 1) // 2, (width + 1) // 2
    padded = np.pad(x.astype(np.float64), [(0, 0), (1, 1), (3, 3), (3, 3), (0, 0)])
    w_f64 = w.astype(np.float64)
    out = np.zeros((batch, depth, out_h, out_w, 64), dtype=np.float64)
    for kd in range(3):
        for kh in range(7):
            for kw in range(7):
                window = padded[
                    :,
                    kd : kd + depth,
                    kh : kh + 2 * out_h : 2,
                    kw : kw + 2 * out_w : 2,
                    :,
                ]
                out += np.einsum("bdhwc,oc->bdhwo", window, w_f64[:, kd, kh, kw, :])
    return out


@given(
    in_shape=st.tuples(
        st.integers(min_value=1, max_value=14),
        st.integers(min_value=1, max_value=14),
        st.integers(min_value=1, max_value=14),
    ),
    target_shape=st.tuples(
        st.integers(min_value=1, max_value=12),
        st.integers(min_value=1, max_value=12),
        st.integers(min_value=1, max_value=12),
    ),
    spacings=st.tuples(
        st.floats(min_value=0.5, max_value=4.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=4.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=4.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_pad_and_center_crop_shape_values_and_affine(
    in_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
    spacings: tuple[float, float, float],
) -> None:
    """Symmetric zero-pad + center-crop preserves interior values and updates origin affine."""
    data = np.arange(int(np.prod(in_shape)), dtype=np.float32).reshape((1, *in_shape)) + 1.0
    affine = np.diag([*spacings, 1.0]).astype(np.float64)
    affine[:3, 3] = [10.0, -5.0, 2.5]
    out, out_affine = pad_and_center_crop(data, affine, target_shape)
    assert out.shape == (1, *target_shape)
    assert out.dtype == np.float32
    assert out.flags.c_contiguous

    expected_shift: list[int] = []
    padded = data
    pad_widths: list[tuple[int, int]] = [(0, 0)]
    for size, target in zip(in_shape, target_shape, strict=True):
        width = max(target - size, 0)
        before = width // 2
        pad_widths.append((before, width - before))
        padded_size = size + width
        start = max((padded_size // 2) - (target // 2), 0)
        expected_shift.append(start - before)
    padded = np.pad(padded, pad_widths, mode="constant", constant_values=0.0)
    slices = tuple(
        slice(max((s // 2) - (t // 2), 0), max((s // 2) - (t // 2), 0) + t)
        for s, t in zip(padded.shape[1:], target_shape, strict=True)
    )
    np.testing.assert_array_equal(out, padded[(slice(None), *slices)])
    expected_origin = affine[:3, :3] @ np.array(expected_shift, dtype=np.float64) + affine[:3, 3]
    np.testing.assert_allclose(out_affine[:3, 3], expected_origin, rtol=0, atol=1e-12)


@settings(max_examples=8, deadline=None)
@given(
    order=st.sampled_from(_AXIS_ORDERS),
    flips=st.tuples(st.booleans(), st.booleans(), st.booleans()),
    hu_values=st.tuples(
        st.floats(min_value=-2000.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-2000.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-2000.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_prepare_orientation_invariance_and_hu_scaling(
    order: tuple[int, int, int],
    flips: tuple[bool, bool, bool],
    hu_values: tuple[float, float, float],
) -> None:
    """Any signed axis permutation at target spacing (1.5,1.5,3) matches the RAS reference."""
    nib = importlib.import_module("nibabel")
    create = cast(Callable[[NDArray[np.float32], NDArray[np.float64]], object], nib.Nifti1Image)
    save = cast(Callable[[object, Path], None], nib.save)

    ras_slab = np.broadcast_to(
        np.array(hu_values, dtype=np.float32)[:, None, None], (3, 4, 5)
    ).copy()
    ras_affine = np.diag([1.5, 1.5, 3.0, 1.0])

    # Build the reoriented volume and affine matching the chosen axis order and flips.
    oriented = ras_slab.transpose(order)
    perm_matrix = np.eye(4, dtype=np.float64)[:, [*order, 3]]
    affine = ras_affine @ perm_matrix
    for ax, flip in enumerate(flips):
        if flip:
            oriented = np.flip(oriented, axis=ax)
            n = oriented.shape[ax]
            flip_mat = np.eye(4, dtype=np.float64)
            flip_mat[ax, ax] = -1.0
            flip_mat[ax, 3] = n - 1
            affine = affine @ flip_mat

    expected_scaled = np.clip((np.array(hu_values, dtype=np.float32) + 1000.0) / 2000.0, 0.0, 1.0)
    expected = np.zeros((1, 1, *SHAPE), dtype=np.float32)
    pb = [(t - s) // 2 for s, t in zip(ras_slab.shape, SHAPE, strict=True)]
    expected[
        0,
        0,
        pb[0] : pb[0] + ras_slab.shape[0],
        pb[1] : pb[1] + ras_slab.shape[1],
        pb[2] : pb[2] + ras_slab.shape[2],
    ] = np.broadcast_to(expected_scaled[:, None, None], ras_slab.shape)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source, output = root / "scan.nii.gz", root / "prepared.npy"
        metadata = root / "meta.json"
        metadata.write_text(
            json.dumps({"Modality": "CT", "IntensityUnits": "HU", "SpatialUnits": "mm"})
        )
        save(create(np.ascontiguousarray(oriented), affine), source)
        prepare(source, metadata_path=metadata, output_path=output)
        actual = np.load(output, allow_pickle=False)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@settings(max_examples=10, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    depth=st.integers(min_value=1, max_value=3),
    height=st.integers(min_value=2, max_value=9),
    width=st.integers(min_value=2, max_value=9),
    pretranspose=st.booleans(),
    seed=st.integers(min_value=0, max_value=200),
)
def test_stem_convolution_matches_reference_for_raw_and_pretransposed_weights(
    batch: int,
    depth: int,
    height: int,
    width: int,
    pretranspose: bool,
    seed: int,
) -> None:
    """Channel-major stem kernel matches reference FP32 math across shapes and weight layouts."""
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((batch, depth, height, width, 3)).astype(np.float32)
    w_np = (rng.standard_normal((64, 3, 7, 7, 3)) * 0.05).astype(np.float32)
    w_mx = mx.array(w_np)
    if pretranspose:
        w_mx = prepare_stem_weight(w_mx)
        assert w_mx.shape == (3, 3, 7, 7, 64)
    actual = stem_convolution(mx.array(x_np), w_mx)
    cast(MlxRuntime, mx).eval(actual)
    actual_np = np.asarray(actual, dtype=np.float32)
    expected = _stem_reference(x_np, w_np)
    assert actual_np.shape == expected.shape
    assert np.isfinite(actual_np).all()
    np.testing.assert_allclose(actual_np, expected, rtol=1e-5, atol=1e-5)


@given(
    depths=st.lists(st.integers(min_value=-2, max_value=4), min_size=1, max_size=6).filter(
        lambda ds: len(ds) != 4 or any(d <= 0 for d in ds)
    )
)
def test_profile_rejects_invalid_stage_depths(depths: list[int]) -> None:
    with pytest.raises(ValueError, match="four positive bottleneck stage depths"):
        Profile(tuple(depths))


@given(
    depths=st.tuples(
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
    )
)
def test_expected_shapes_count_and_32ch_conv2_alignment(depths: tuple[int, int, int, int]) -> None:
    shapes = expected_shapes(Profile(depths))
    expected_count = 5 + (sum(depths) - 4) * 15 + 4 * 20
    assert len(shapes) == expected_count
    for name, shape in shapes.items():
        if name.endswith(".conv2.weight"):
            assert shape[1:4] == (3, 3, 3)
            assert shape[0] == shape[4] and shape[0] % 32 == 0


def test_default_profile_has_775_tensors() -> None:
    assert len(expected_shapes(DEFAULT_PROFILE)) == 775


@settings(max_examples=8, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    spatial=st.tuples(
        st.integers(min_value=8, max_value=12),
        st.integers(min_value=8, max_value=12),
        st.integers(min_value=8, max_value=12),
    ),
    seed=st.integers(min_value=0, max_value=100),
)
def test_encoder_nax_matches_conv3d_and_rejects_nonfinite_or_bad_intervention(
    batch: int,
    spatial: tuple[int, int, int],
    seed: int,
) -> None:
    """NAX+compiled path matches standard mx.conv3d and preserves validation contracts."""
    profile = Profile((1, 1, 1, 1))
    weights = _make_stub_weights(profile, seed)
    rng = np.random.default_rng(seed + 1)
    vol_np = rng.uniform(0.0, 1.0, size=(batch, 1, *spatial)).astype(np.float32)
    vol_mx = mx.array(vol_np)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MEDMLX_NAX_CONV", "0")
        enc_ref = ImageEncoder(weights, profile)
        out_ref = enc_ref.encode(vol_mx)

    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("MEDMLX_NAX_CONV", raising=False)
        enc_nax = ImageEncoder(weights, profile)
        out_nax = enc_nax.encode(vol_mx)

    assert out_nax.pooled.shape == (1, batch, 2048)
    assert len(out_nax.spatial) == 4
    for index, (actual, expected) in enumerate(
        zip((out_nax.pooled, *out_nax.spatial), (out_ref.pooled, *out_ref.spatial), strict=True)
    ):
        a = np.asarray(actual, dtype=np.float32)
        b = np.asarray(expected, dtype=np.float32)
        assert a.shape == b.shape and np.isfinite(a).all()
        atol = max(2e-5, 16 * float(np.finfo(np.float32).eps) * float(np.max(np.abs(b))))
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=atol)
        if index > 0:
            denom = float(np.linalg.norm(b))
            rel_l2 = float(np.linalg.norm(a - b)) / max(denom, 1e-12)
            assert rel_l2 < 1e-5

    bad = vol_np.copy()
    bad[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonempty and finite"):
        enc_nax.encode(mx.array(bad))

    with pytest.raises(ValueError, match="preserve feature shape and dtype"):
        enc_nax.encode(vol_mx, intervention=lambda _site, val: mx.zeros((1,), dtype=val.dtype))


@given(overwrite=st.sampled_from([0, 1, "true", "false", None]))
def test_runner_rejects_non_bool_overwrite(overwrite: object) -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "input.npy"
        np.save(source, np.zeros((1, 1, 2, 2, 2), np.float32), allow_pickle=False)
        with pytest.raises(InvalidInputError, match="overwrite must be true or false"):
            run(
                input_path=str(source),
                weights_path=str(root / "weights"),
                output_dir=str(root / "out"),
                overwrite=cast(bool, overwrite),
            )


@given(payload=st.sampled_from([b"", b"\x93NUMPY", b"\x93NUMPY\x01\x00\x10\x00"]))
def test_read_tensor_converts_empty_or_truncated_npy_eoferror_to_invalid_input(
    payload: bytes,
) -> None:
    """Empty or truncated .npy files raise InvalidInputError rather than leaking EOFError."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "empty.npy"
        source.write_bytes(payload)
        weights = root / "weights"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        (weights / "model.safetensors").write_bytes(b"unused")
        with pytest.raises(InvalidInputError, match=r"not a readable \.npy tensor"):
            run(
                input_path=str(source),
                weights_path=str(weights),
                output_dir=str(root / "out"),
            )


@given(
    shape=st.one_of(
        st.tuples(
            st.integers(1, 3),
            st.integers(2, 4),
            st.integers(1, 3),
            st.integers(1, 3),
            st.integers(1, 3),
        ),
        st.tuples(st.integers(1, 3), st.integers(1, 3), st.integers(1, 3), st.integers(1, 3)),
    ),
    dtype_name=st.sampled_from(["float16", "float32", "int32"]),
    nonfinite=st.booleans(),
)
def test_runner_rejects_invalid_tensor_shape_dtype_or_nonfinite(
    shape: tuple[int, ...],
    dtype_name: str,
    nonfinite: bool,
) -> None:
    valid_shape = len(shape) == 5 and shape[1] == 1
    if valid_shape and dtype_name == "float32" and not nonfinite:
        return
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "tensor.npy"
        arr = np.zeros(shape, dtype=np.dtype(dtype_name))
        if nonfinite and np.issubdtype(arr.dtype, np.floating):
            arr.flat[0] = np.inf
        np.save(source, arr, allow_pickle=False)
        weights = root / "weights"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        (weights / "model.safetensors").write_bytes(b"unused")
        with pytest.raises(InvalidInputError):
            run(
                input_path=str(source),
                weights_path=str(weights),
                output_dir=str(root / "out"),
            )


@given(
    overwrite=st.booleans(),
    target_name=st.sampled_from(["features.npz", "features.json"]),
)
def test_runner_publish_never_follows_preexisting_target_symlinks(
    overwrite: bool,
    target_name: str,
) -> None:
    """Protect output targets from symlink overwrites via medmlx_core.files.publish."""

    class StubEncoder:
        def encode(self, values: mx.array) -> Encoding:
            return Encoding(pooled=values, spatial=(values,))

    def load_stub(_path: str | Path, *, prepare_for_reuse: bool) -> StubEncoder:
        assert not prepare_for_reuse
        return StubEncoder()

    with pytest.MonkeyPatch.context() as mp, TemporaryDirectory() as tmp:
        mp.setattr(merlin_mlx, "load_encoder", load_stub)
        root = Path(tmp)
        source = root / "input.npy"
        np.save(source, np.zeros((1, 1, 2, 2, 2), np.float32), allow_pickle=False)
        weights = root / "weights"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        (weights / "model.safetensors").write_bytes(b"unused")
        output = root / "out"
        output.mkdir()
        victim = root / "victim.txt"
        victim.write_text("sentinel")
        target = output / target_name
        target.symlink_to(victim)

        if not overwrite:
            with pytest.raises(InvalidInputError, match="Output exists"):
                run(
                    input_path=str(source),
                    weights_path=str(weights),
                    output_dir=str(output),
                    overwrite=False,
                )
            assert target.is_symlink()
        else:
            run(
                input_path=str(source),
                weights_path=str(weights),
                output_dir=str(output),
                overwrite=True,
            )
            assert target.is_file() and not target.is_symlink()
        assert victim.read_text() == "sentinel"
