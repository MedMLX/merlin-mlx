"""Native FP32 Merlin I3ResNet image-embedding path on Metal."""

from __future__ import annotations

import importlib
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from medmlx_core.nax_conv import (
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
    nax_single_slab,
)
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import NeuralRuntime
from medmlx_core.weights import load_tensors

from merlin_mlx._stem import prepare_stem_weight, stem_convolution
from merlin_mlx.bundle import (
    DEFAULT_PROFILE,
    FIVE_YEAR_COUNT,
    Profile,
    classifier_shapes,
    expected_shapes,
    read_profile,
)

if TYPE_CHECKING:
    from mlx.core import array

# Stages whose bottlenecks are evaluated one at a time: the two with the largest
# feature maps.
_BLOCK_BARRIER_STAGES = 2
_STEM_POOL_SLAB = 16
_DEEP_BLOCK_BARRIER_STRIDE = 6


@lru_cache(maxsize=1)
def _nn() -> NeuralRuntime:
    return cast(NeuralRuntime, importlib.import_module("mlx.nn"))


@dataclass(frozen=True)
class Encoding:
    pooled: array
    spatial: tuple[array, ...]
    probabilities: array


type Intervention = Callable[[str, array], array]


class ImageBackbone:
    """Merlin's I3ResNet from ``conv1`` through ``layer4``, without a head.

    Input: prepared FP32 (B,1,H,W,D). The convolutions see depth first, as
    upstream's permute to (B,C,D,H,W) does; every grid is channels last.
    """

    def __init__(
        self,
        weights: Mapping[str, array],
        profile: Profile = DEFAULT_PROFILE,
        *,
        prepare_for_reuse: bool = True,
    ) -> None:
        mx = import_mlx()
        self._mx = mx
        self._nn = _nn()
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
        # Precompute stem weight transpose, frozen BatchNorm scale/offset, pooling
        # layer, and NAX-packed 3x3x3 stride-1 weights once at load time.
        self._stem_weight = prepare_stem_weight(self.weights["conv1.weight"], mx=mx)
        self._bn_params: dict[str, tuple[array, array]] = {}
        variances: list[array] = []
        for name in self.weights:
            if name.endswith(".running_var"):
                variances.append(self.weights[name])
                key = name.removesuffix(".running_var")
                alpha = (
                    mx.rsqrt(self.weights[key + ".running_var"] + 1e-5)
                    * self.weights[key + ".weight"]
                )
                beta = self.weights[key + ".bias"] - self.weights[key + ".running_mean"] * alpha
                self._bn_params[key] = (alpha, beta)
        self._maxpool = self._nn.MaxPool3d(3, stride=2, padding=1)
        self._slab_maxpool = self._nn.MaxPool3d(3, stride=2, padding=(0, 1, 1))
        self._packed_conv2: dict[str, array] = {}
        self._zero_biases: dict[int, array] = {}
        if prepare_for_reuse and nax_available(mx):
            cache = PackedWeightCache()
            for stage, depth in enumerate(self.profile.depths, 1):
                width = 64 * 2 ** (stage - 1)
                for block in range(depth):
                    key = f"layer{stage}.{block}.conv2"
                    conv_weight = self.weights[key + ".weight"]
                    if nax_eligible(conv_weight, layout="ndhwc"):
                        self._packed_conv2[key] = cache.get(conv_weight, layout="ndhwc", mx=mx)
                        if width not in self._zero_biases:
                            self._zero_biases[width] = mx.zeros((width,), dtype=mx.float32)
        # Epsilon can hide a negative variance while leaving a finite, incorrect gain.
        valid_variances = mx.all(mx.concatenate(variances) >= 0)
        mx.eval(
            valid_variances,
            self._stem_weight,
            self._bn_params,
            self._packed_conv2,
            list(self._zero_biases.values()),
        )
        if not bool(valid_variances.item()):
            raise ValueError("Invalid BatchNorm running variance")
        # A stored bound method would keep the entire checkpoint alive between runs.
        # Only reusable encoders need a compiled callable per bottleneck.
        self._blocks: dict[tuple[int, int], Callable[[array], array]] = {}
        if prepare_for_reuse:
            owner = weakref.proxy(self)
            for stage, depth in enumerate(self.profile.depths, 1):
                for block in range(depth):
                    run_block = partial(type(self)._run_block, owner, stage=stage, block=block)
                    self._blocks[stage, block] = mx.compile(run_block)

    def _conv(
        self,
        x: array,
        key: str,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> array:
        return self._mx.conv3d(x, self.weights[key + ".weight"], stride=stride, padding=padding)

    def _conv2(self, x: array, key: str, stride: int) -> array:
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
                    mx=self._mx,
                )
        return self._conv(x, key, stride, 1)

    def _bn(self, x: array, key: str) -> array:
        alpha, beta = self._bn_params[key]
        return x * alpha + beta

    def _stem_forward(self, volume: array) -> array:
        x_in = self._mx.transpose(volume, (0, 4, 2, 3, 1))
        alpha, beta = self._bn_params["bn1"]
        depth = int(x_in.shape[1])
        if depth < 32:
            x = stem_convolution(
                x_in,
                self._stem_weight,
                bn_alpha=alpha,
                bn_beta=beta,
                fuse_bn_relu=True,
                mx=self._mx,
            )
            return self._maxpool(x)
        evaluate = self._mx.eval
        pooled_d = (depth + 1) // 2
        slabs: list[array] = []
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
                mx=self._mx,
            )
            pad_before = 1 if p0 == 0 else 0
            pad_after = z_hi_target - z_hi
            if pad_before or pad_after:
                slab = self._mx.pad(
                    slab,
                    [(0, 0), (pad_before, pad_after), (0, 0), (0, 0), (0, 0)],
                    constant_values=-float("inf"),
                )
            pooled_slab = self._slab_maxpool(slab)
            evaluate(pooled_slab)
            slabs.append(pooled_slab)
        return self._mx.concatenate(slabs, axis=1)

    def _run_block(self, x: array, stage: int, block: int) -> array:
        key = f"layer{stage}.{block}"
        stride = 2 if stage > 1 and block == 0 else 1
        residual = x
        h = self._nn.relu(self._bn(self._conv(x, key + ".conv1"), key + ".bn1"))
        h = self._nn.relu(self._bn(self._conv2(h, key + ".conv2", stride), key + ".bn2"))
        h = self._bn(self._conv(h, key + ".conv3"), key + ".bn3")
        if block == 0:
            residual = self._bn(self._conv(x, key + ".downsample.0", stride), key + ".downsample.1")
        return self._nn.relu(h + residual)

    def _forward(
        self, volume: array, *, include_spatial: bool, intervention: Intervention | None = None
    ) -> tuple[array, tuple[array, ...]]:
        """Evaluate the stem and each bottleneck before building the next.

        The two largest stages are evaluated block by block and the others once
        per stage. The operations are unchanged, so the features are too.
        """
        evaluate = self._mx.eval
        x = self._stem_forward(volume)
        evaluate(x)
        spatial: list[array] = []
        for stage, depth in enumerate(self.profile.depths, 1):
            for block in range(depth):
                if self._blocks:
                    x = self._blocks[stage, block](x)
                else:
                    x = self._run_block(x, stage, block)
                if stage <= _BLOCK_BARRIER_STAGES or (block + 1) % _DEEP_BLOCK_BARRIER_STRIDE == 0:
                    evaluate(x)
            evaluate(x)
            if intervention is not None:
                changed = intervention(f"layer{stage}", x)
                if changed.shape != x.shape or changed.dtype != x.dtype:
                    raise ValueError("Intervention must preserve feature shape and dtype")
                x = changed
                evaluate(x)
            if include_spatial:
                spatial.append(x)
            elif not bool(self._mx.all(self._mx.isfinite(x)).item()):
                # Check each grid before letting its buffer go.
                raise ValueError("Merlin produced nonfinite features")
        return x, tuple(spatial)

    def _check(self, volume: array) -> None:
        if volume.ndim != 5 or volume.shape[1] != 1 or volume.dtype != self._mx.float32:
            raise ValueError("Expected prepared float32 Merlin volume (B,1,H,W,D)")
        if min(volume.shape) <= 0 or not bool(self._mx.all(self._mx.isfinite(volume)).item()):
            raise ValueError("Volume must be nonempty and finite")

    def grid(self, volume: array) -> array:
        """Final-stage features, (B,D,H,W,2048), before pooling."""
        self._check(volume)
        with self._mx.stream(self._mx.gpu):
            last, _ = self._forward(volume, include_spatial=False)
        return last


class ImageEncoder(ImageBackbone):
    """Preserve Merlin's ImageEmbedding, PhenotypeCls and FiveYearPred forwards.

    Input: prepared FP32 (B,1,H,W,D). Pooled output: (1,B,2048), unnormalized,
    with the upstream leading axis. Spatial grids: (B,D,H,W,C), after each ResNet
    stage. Probabilities: (B,classes) sigmoid outputs of the classifier applied to
    the pooled features: 1,692 phenotypes or six five-year diseases, depending on
    the checkpoint. The contrastive and text heads are not included.
    """

    def __init__(
        self,
        weights: Mapping[str, array],
        profile: Profile = DEFAULT_PROFILE,
        *,
        prepare_for_reuse: bool = True,
    ) -> None:
        head = classifier_shapes(profile)
        expected = expected_shapes(profile) | head
        if weights.keys() != expected.keys():
            raise ValueError(
                f"Merlin tensor mismatch: missing={sorted(expected.keys() - weights.keys())}, "
                f"unexpected={sorted(weights.keys() - expected.keys())}"
            )
        backbone = {name: value for name, value in weights.items() if name not in head}
        super().__init__(backbone, profile, prepare_for_reuse=prepare_for_reuse)
        for name, shape in head.items():
            value = weights[name]
            if value.shape != shape or value.dtype != self._mx.float32:
                raise ValueError(f"Expected {name} shape={shape}, dtype=float32")
            self.weights[name] = value

    def encode(
        self, volume: array, *, intervention: Intervention | None = None,
        include_spatial: bool = True,
    ) -> Encoding:
        """Return an empty spatial tuple when only pooled features and scores are needed."""
        self._check(volume)
        with self._mx.stream(self._mx.gpu):
            last, spatial = self._forward(
                volume, include_spatial=include_spatial, intervention=intervention
            )
            pooled = self._mx.mean(last, axis=(1, 2, 3))[None]
            # Upstream applies its 1x1x1 classifier to the pooled features, then a
            # sigmoid: one independent probability per output.
            probabilities = self._mx.sigmoid(
                self._mx.addmm(
                    self.weights["classifier.bias"],
                    pooled[0],
                    self.weights["classifier.weight"].T,
                )
            )
            all_finite = self._mx.all(self._mx.isfinite(pooled))
            for value in (*spatial, probabilities):
                all_finite = all_finite & self._mx.all(self._mx.isfinite(value))
            self._mx.eval(pooled, spatial, probabilities, all_finite)
            if not bool(all_finite.item()):
                raise ValueError("Merlin produced nonfinite features")
        return Encoding(pooled, spatial, probabilities)


def load_encoder(bundle: str | Path, *, prepare_for_reuse: bool = True) -> ImageEncoder:
    """Load an explicitly converted image-tower bundle; never unpickle at inference."""
    root = Path(bundle)
    profile = read_profile(root)
    # Only used to name the matching Hub repository in setup hints.
    model_id = "merlin-five-year" if profile.classes == FIVE_YEAR_COUNT else "merlin"
    weights = load_tensors(
        root / "model.safetensors",
        model_id=model_id,
        label="Merlin",
        shapes=expected_shapes(profile),
    )
    weights |= load_tensors(
        root / "classifier.safetensors",
        model_id=model_id,
        label="Merlin classifier",
        shapes=classifier_shapes(profile),
    )
    return ImageEncoder(weights, profile, prepare_for_reuse=prepare_for_reuse)
