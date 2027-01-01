"""Stem kernel, NAX parity, weight validation, and weight-release invariants."""

from __future__ import annotations

import weakref

import mlx.core as mx
import numpy as np
import pytest
from medmlx_core.runtime import evaluate, import_mlx
from numpy.typing import NDArray

from merlin_mlx._stem import prepare_stem_weight, stem_convolution
from merlin_mlx.bundle import Profile, classifier_shapes, expected_shapes
from merlin_mlx.encoder import ImageEncoder


def _make_stub_weights(profile: Profile, seed: int) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    weights: dict[str, mx.array] = {}
    for name, shape in (expected_shapes(profile) | classifier_shapes(profile)).items():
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
    """The 3x7x7 convolution over one channel repeated three times, as upstream feeds it."""
    batch, depth, height, width, _ = x.shape
    out_h, out_w = (height + 1) // 2, (width + 1) // 2
    padded = np.pad(x.astype(np.float64), [(0, 0), (1, 1), (3, 3), (3, 3), (0, 0)])
    padded = np.repeat(padded, 3, axis=-1)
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


@pytest.mark.parametrize(
    "batch, depth, height, width, d_start, d_stop, seed",
    [
        (1, 1, 2, 2, 0, 1, 0),
        (1, 2, 5, 7, 0, 2, 17),
        (2, 3, 9, 8, 1, 3, 42),
        (2, 4, 7, 6, 1, 2, 99),
    ],
)
def test_stem_convolution_matches_reference_for_depth_slabs(
    batch: int,
    depth: int,
    height: int,
    width: int,
    d_start: int,
    d_stop: int,
    seed: int,
) -> None:
    """The stem kernel matches convolution, BatchNorm and ReLU on any range of output depths."""
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((batch, depth, height, width, 1)).astype(np.float32)
    w_np = (rng.standard_normal((64, 3, 7, 7, 3)) * 0.05).astype(np.float32)
    alpha, beta = rng.uniform(-1.5, 1.5, (2, 64)).astype(np.float32)
    runtime = import_mlx()
    actual = stem_convolution(
        mx.array(x_np),
        prepare_stem_weight(mx.array(w_np), mx=runtime),
        bn_alpha=mx.array(alpha),
        bn_beta=mx.array(beta),
        d_start=d_start,
        d_stop=d_stop,
        mx=runtime,
    )
    evaluate(actual)
    actual_np = np.asarray(actual, dtype=np.float32)
    expected = np.maximum(_stem_reference(x_np, w_np)[:, d_start:d_stop] * alpha + beta, 0.0)
    assert actual_np.shape == expected.shape
    assert np.isfinite(actual_np).all()
    np.testing.assert_allclose(actual_np, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "batch, spatial, seed",
    [
        (1, (8, 8, 8), 3),
        (2, (10, 12, 9), 19),
    ],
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
        zip(
            (out_nax.pooled, *out_nax.spatial, out_nax.probabilities),
            (out_ref.pooled, *out_ref.spatial, out_ref.probabilities),
            strict=True,
        )
    ):
        a = np.asarray(actual, dtype=np.float32)
        b = np.asarray(expected, dtype=np.float32)
        assert a.shape == b.shape and np.isfinite(a).all()
        atol = max(2e-5, 16 * float(np.finfo(np.float32).eps) * float(np.max(np.abs(b))))
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=atol)
        if 0 < index < 5:
            denom = float(np.linalg.norm(b))
            rel_l2 = float(np.linalg.norm(a - b)) / max(denom, 1e-12)
            assert rel_l2 < 1e-5

    bad = vol_np.copy()
    bad[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonempty and finite"):
        enc_nax.encode(mx.array(bad))

    with pytest.raises(ValueError, match="preserve feature shape and dtype"):
        enc_nax.encode(vol_mx, intervention=lambda _site, val: mx.zeros((1,), dtype=val.dtype))


def test_direct_encoder_refuses_undersized_stem_weights() -> None:
    """A caller constructing the encoder directly can bypass checkpoint validation."""
    profile = Profile((1, 1, 1, 1))
    weights = _make_stub_weights(profile, 0)
    weights["conv1.weight"] = weights["conv1.weight"][:1]
    with pytest.raises(ValueError, match=r"conv1\.weight"):
        ImageEncoder(weights, profile, prepare_for_reuse=False)


def test_reject_negative_batchnorm_variance() -> None:
    """The normalization epsilon can conceal a small negative running variance."""
    profile = Profile((1, 1, 1, 1))
    weights = _make_stub_weights(profile, 0)
    weights["bn1.running_var"] = mx.full((64,), -5e-6, dtype=mx.float32)
    with pytest.raises(ValueError, match="variance"):
        ImageEncoder(weights, profile, prepare_for_reuse=False)
