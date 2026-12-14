"""Native FP32 Merlin I3ResNet image-embedding path on Metal."""

from __future__ import annotations

import importlib
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast

import mlx.core as mx
from medmlx_core.nax_conv import (
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
    nax_single_slab,
)
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MlxRuntime, NeuralRuntime
from medmlx_core.weights import load_tensors

from merlin_mlx._stem import prepare_stem_weight, stem_convolution
from merlin_mlx.bundle import DEFAULT_PROFILE, Profile, expected_shapes, read_profile

nn = cast(NeuralRuntime, importlib.import_module("mlx.nn"))

# Stages whose bottlenecks are evaluated one at a time: the two with the largest
# feature maps.
_BLOCK_BARRIER_STAGES = 2
_STEM_POOL_SLAB = 16
_DEEP_BLOCK_BARRIER_STRIDE = 6


@dataclass(frozen=True)
class Encoding:
    pooled: mx.array
    spatial: tuple[mx.array, ...]


Intervention = Callable[[str, mx.array], mx.array]


class ImageEncoder:
    """Preserve Merlin's ImageEmbedding=True forward, including its leading axis.

    Input: prepared FP32 (B,1,H,W,D). Pooled output: (1,B,2048), unnormalized.
    Spatial grids: (B,D,H,W,C), after each ResNet stage. Text, phenotype, and
    risk heads are outside this image-embedding execution path.
    """

    def __init__(
        self,
        weights: Mapping[str, mx.array],
        profile: Profile = DEFAULT_PROFILE,
        *,
        prepare_for_reuse: bool = True,
    ) -> None:
        import_mlx()
        expected = expected_shapes(profile)
        if weights.keys() != expected.keys():
            raise ValueError(
                f"Merlin tensor mismatch: missing={sorted(expected.keys() - weights.keys())}, "
                f"unexpected={sorted(weights.keys() - expected.keys())}"
            )
        for name, shape in expected.items():
            value = weights[name]
            if value.shape != shape or value.dtype != mx.float32:
                raise ValueError(f"Expected {name} shape={shape}, dtype=float32")
        self.weights = dict(weights)
        self.profile = profile
        runtime = cast(MlxRuntime, mx)
        # Precompute stem weight transpose, frozen BatchNorm scale/offset, pooling
        # layer, and NAX-packed 3x3x3 stride-1 weights once at load time.
        self._stem_weight = prepare_stem_weight(self.weights["conv1.weight"])
        self._bn_params: dict[str, tuple[mx.array, mx.array]] = {}
        for name in self.weights:
            if name.endswith(".running_var"):
                key = name.removesuffix(".running_var")
                alpha = (
                    mx.rsqrt(self.weights[key + ".running_var"] + 1e-5)
                    * self.weights[key + ".weight"]
                )
                beta = self.weights[key + ".bias"] - self.weights[key + ".running_mean"] * alpha
                self._bn_params[key] = (alpha, beta)
        self._maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        self._slab_maxpool = nn.MaxPool3d(3, stride=2, padding=(0, 1, 1))
        self._packed_conv2: dict[str, mx.array] = {}
        self._zero_biases: dict[int, mx.array] = {}
        if prepare_for_reuse and nax_available(runtime):
            cache = PackedWeightCache()
            for stage, depth in enumerate(self.profile.depths, 1):
                width = 64 * 2 ** (stage - 1)
                for block in range(depth):
                    key = f"layer{stage}.{block}.conv2"
                    conv_weight = self.weights[key + ".weight"]
                    if nax_eligible(conv_weight, layout="ndhwc"):
                        self._packed_conv2[key] = cache.get(conv_weight, layout="ndhwc", mx=runtime)
                        if width not in self._zero_biases:
                            self._zero_biases[width] = mx.zeros((width,), dtype=mx.float32)
        runtime.eval(
            self._stem_weight,
            self._bn_params,
            self._packed_conv2,
            list(self._zero_biases.values()),
        )
        # A stored bound method would keep the entire checkpoint alive between runs.
        # Only reusable encoders need a compiled callable per bottleneck.
        self._blocks: dict[tuple[int, int], Callable[[mx.array], mx.array]] = {}
        if prepare_for_reuse:
            owner = weakref.proxy(self)
            for stage, depth in enumerate(self.profile.depths, 1):
                for block in range(depth):
                    run_block = partial(type(self)._run_block, owner, stage=stage, block=block)
                    self._blocks[stage, block] = cast(
                        Callable[[mx.array], mx.array], mx.compile(run_block)
                    )

    def _conv(
        self,
        x: mx.array,
        key: str,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> mx.array:
        return mx.conv3d(x, self.weights[key + ".weight"], stride=stride, padding=padding)

    def _conv2(self, x: mx.array, key: str, stride: int) -> mx.array:
        packed = self._packed_conv2.get(key)
        if packed is not None:
            channels = int(x.shape[-1])
            spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
            if nax_conv3d_beneficial(
                spatial, channels, channels, stride=stride, dtype_bits=32
            ) and nax_single_slab(
                int(x.shape[0]),
                *spatial,
                channels,
                exact=True,
                stride=stride,
                channels_last=True,
                out_channels=channels,
            ):
                return nax_conv3d(
                    x,
                    packed,
                    self._zero_biases[channels],
                    layout="ndhwc",
                    stride=stride,
                    mx=cast(MlxRuntime, mx),
                )
        return self._conv(x, key, stride, 1)

    def _bn(self, x: mx.array, key: str) -> mx.array:
        alpha, beta = self._bn_params[key]
        return x * alpha + beta

    def _stem_forward(self, volume: mx.array) -> mx.array:
        x_in = mx.transpose(volume, (0, 4, 2, 3, 1))
        alpha, beta = self._bn_params["bn1"]
        depth = int(x_in.shape[1])
        if depth < 32:
            x = stem_convolution(
                x_in,
                self._stem_weight,
                bn_alpha=alpha,
                bn_beta=beta,
                fuse_bn_relu=True,
            )
            return self._maxpool(x)
        evaluate = cast(MlxRuntime, mx).eval
        pooled_d = (depth + 1) // 2
        slabs: list[mx.array] = []
        for p0 in range(0, pooled_d, _STEM_POOL_SLAB):
            p1 = min(pooled_d, p0 + _STEM_POOL_SLAB)
            z_lo = max(0, 2 * p0 - 1)
            z_hi_target = 2 * (p1 - 1) + 2
            z_hi = min(depth, z_hi_target)
            slab = stem_convolution(
                x_in,
                self._stem_weight,
                bn_alpha=alpha,
                bn_beta=beta,
                fuse_bn_relu=True,
                d_start=z_lo,
                d_stop=z_hi,
            )
            pad_before = 1 if p0 == 0 else 0
            pad_after = z_hi_target - z_hi
            if pad_before or pad_after:
                slab = mx.pad(
                    slab,
                    [(0, 0), (pad_before, pad_after), (0, 0), (0, 0), (0, 0)],
                    constant_values=-float("inf"),
                )
            pooled_slab = self._slab_maxpool(slab)
            evaluate(pooled_slab)
            slabs.append(pooled_slab)
        return mx.concatenate(slabs, axis=1)

    def _run_block(self, x: mx.array, stage: int, block: int) -> mx.array:
        key = f"layer{stage}.{block}"
        stride = 2 if stage > 1 and block == 0 else 1
        residual = x
        h = nn.relu(self._bn(self._conv(x, key + ".conv1"), key + ".bn1"))
        h = nn.relu(self._bn(self._conv2(h, key + ".conv2", stride), key + ".bn2"))
        h = self._bn(self._conv(h, key + ".conv3"), key + ".bn3")
        if block == 0:
            residual = self._bn(self._conv(x, key + ".downsample.0", stride), key + ".downsample.1")
        return nn.relu(h + residual)

    def _run_stage(self, x: mx.array, stage: int, depth: int) -> mx.array:
        for block in range(depth):
            x = self._run_block(x, stage, block)
        return x

    def _forward(self, volume: mx.array) -> tuple[mx.array, ...]:
        """Evaluate the stem and each bottleneck before building the next.

        The two largest stages are evaluated block by block and the others once
        per stage. The operations are unchanged, so the features are too.
        """
        evaluate = cast(MlxRuntime, mx).eval
        x = self._stem_forward(volume)
        evaluate(x)
        spatial: list[mx.array] = []
        for stage, depth in enumerate(self.profile.depths, 1):
            for block in range(depth):
                if self._blocks:
                    x = self._blocks[stage, block](x)
                else:
                    x = self._run_block(x, stage, block)
                if stage <= _BLOCK_BARRIER_STAGES or (block + 1) % _DEEP_BLOCK_BARRIER_STRIDE == 0:
                    evaluate(x)
            evaluate(x)
            spatial.append(x)
        pooled = mx.mean(x, axis=(1, 2, 3))[None]
        return (pooled, *spatial)

    def encode(self, volume: mx.array, *, intervention: Intervention | None = None) -> Encoding:
        if volume.ndim != 5 or volume.shape[1] != 1 or volume.dtype != mx.float32:
            raise ValueError("Expected prepared float32 Merlin volume (B,1,H,W,D)")
        if min(volume.shape) <= 0 or not bool(mx.all(mx.isfinite(volume)).item()):
            raise ValueError("Volume must be nonempty and finite")
        with mx.stream(mx.gpu):
            if intervention is None:
                pooled, *spatial_outputs = self._forward(volume)
                spatial = tuple(spatial_outputs)
            else:
                x = self._stem_forward(volume)
                spatial_acc: list[mx.array] = []
                for stage, depth in enumerate(self.profile.depths, 1):
                    x = self._run_stage(x, stage, depth)
                    changed = intervention(f"layer{stage}", x)
                    if changed.shape != x.shape or changed.dtype != x.dtype:
                        raise ValueError("Intervention must preserve feature shape and dtype")
                    x = changed
                    spatial_acc.append(x)
                pooled = mx.mean(x, axis=(1, 2, 3))[None]
                spatial = tuple(spatial_acc)
            all_finite = mx.all(mx.isfinite(pooled))
            for value in spatial:
                all_finite = all_finite & mx.all(mx.isfinite(value))
            cast(MlxRuntime, mx).eval(pooled, spatial, all_finite)
            if not bool(all_finite.item()):
                raise ValueError("Merlin produced nonfinite features")
        return Encoding(pooled, spatial)


def load_encoder(bundle: str | Path, *, prepare_for_reuse: bool = True) -> ImageEncoder:
    """Load an explicitly converted image-tower bundle; never unpickle at inference."""
    import_mlx()
    root = Path(bundle)
    profile = read_profile(root)
    weights = load_tensors(
        root / "model.safetensors",
        model_id="merlin",
        label="Merlin",
        shapes=expected_shapes(profile),
    )
    return ImageEncoder(weights, profile, prepare_for_reuse=prepare_for_reuse)
