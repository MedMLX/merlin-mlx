"""Channel-major FP32 reduction for Merlin's fixed first convolution.

The released checkpoint amplifies first-layer rounding through frozen BatchNorm.
MLX's kernel-major convolution reduction fails the spatial comparison criteria;
channel-major sequential FMA restores the upstream CUDA FP32 comparison contract.
The remaining encoder convolutions use the standard MLX implementation.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array

_SOURCE = r"""
uint co = thread_position_in_threadgroup.x;
uint dy = thread_position_in_threadgroup.y;
uint tid = dy * 64 + co;
uint ow0 = threadgroup_position_in_grid.x * 4;
uint oh0 = threadgroup_position_in_grid.y * 4;
uint bd = threadgroup_position_in_grid.z;
int od = int(D_START) + int(bd % OD_OUT);
int batch = int(bd / OD_OUT);

constexpr int PATCH_ELEMS = C_IN * 3 * 13 * 13;
threadgroup float patch[PATCH_ELEMS];
for (int idx = int(tid); idx < PATCH_ELEMS; idx += 256) {
    int tmp = idx;
    int ci_l = (C_IN == 1) ? 0 : (tmp % C_IN);
    if (C_IN > 1) tmp /= C_IN;
    int lx = tmp % 13;
    tmp /= 13;
    int ly = tmp % 13;
    int lz = tmp / 13;
    int z = od + lz - 1;
    int y = 2 * int(oh0) + ly - 3;
    int xx = 2 * int(ow0) + lx - 3;
    float val = 0.0f;
    if (z >= 0 && z < int(D) && y >= 0 && y < int(H) && xx >= 0 && xx < int(W)) {
        size_t gidx = ((((size_t)batch * D + z) * H + y) * W + xx) * C_IN + ci_l;
        val = x[gidx];
    }
    patch[idx] = val;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

int oh = int(oh0 + dy);
if (oh >= int(OH)) return;

float acc0 = 0.0f;
float acc1 = 0.0f;
float acc2 = 0.0f;
float acc3 = 0.0f;
// Preserve C, KD, KH, KW ordering and one FP32 rounding per fused multiply-add.
for (int ci = 0; ci < 3; ++ci) {
    for (int kd = 0; kd < 3; ++kd) {
        for (int kh = 0; kh < 7; ++kh) {
            for (int kw = 0; kw < 7; ++kw) {
                float weight = w[(((ci * 3 + kd) * 7 + kh) * 7 + kw) * 64 + co];
                int py = int(2 * dy) + kh;
                int p0 = (C_IN == 1)
                    ? ((kd * 13 + py) * 13 + kw)
                    : (((kd * 13 + py) * 13 + kw) * 3 + ci);
                int step = (C_IN == 1) ? 2 : 6;
                acc0 = metal::fma(patch[p0], weight, acc0);
                acc1 = metal::fma(patch[p0 + step], weight, acc1);
                acc2 = metal::fma(patch[p0 + 2 * step], weight, acc2);
                acc3 = metal::fma(patch[p0 + 3 * step], weight, acc3);
            }
        }
    }
}

float accs[4] = {acc0, acc1, acc2, acc3};
float alpha = FUSE_BN_RELU ? bn_alpha[co] : 1.0f;
float beta = FUSE_BN_RELU ? bn_beta[co] : 0.0f;
for (int dx = 0; dx < 4; ++dx) {
    int ow = int(ow0) + dx;
    if (ow < int(OW)) {
        float v = accs[dx];
        if (FUSE_BN_RELU) {
            v = v * alpha + beta;
            v = metal::isnan(v) ? v : metal::max(v, 0.0f);
        }
        out[(((size_t)bd * OH + oh) * OW + ow) * 64 + co] = v;
    }
}
"""

@lru_cache(maxsize=1)
def _stem_kernel() -> MetalKernel:
    return import_mlx().fast.metal_kernel(
        name="merlin_stem_fp32_tiled",
        input_names=["x", "w", "bn_alpha", "bn_beta"],
        output_names=["out"],
        source=_SOURCE,
        header="#pragma clang fp contract(off)\n",
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _dummy_bn_params() -> tuple[array, array]:
    mx = import_mlx()
    return mx.ones((64,), dtype=mx.float32), mx.zeros((64,), dtype=mx.float32)


def prepare_stem_weight(weight: array, *, mx: MlxRuntime | None = None) -> array:
    """Pre-transpose ``(64,3,7,7,3)`` stem weights to contiguous ``(3,3,7,7,64)``."""
    runtime = import_mlx() if mx is None else mx
    if weight.shape == (3, 3, 7, 7, 64):
        return runtime.contiguous(weight)
    if weight.shape != (64, 3, 7, 7, 3):
        raise ValueError(f"Expected conv1.weight shape (64,3,7,7,3), got {weight.shape}")
    return runtime.contiguous(runtime.transpose(weight, (4, 1, 2, 3, 0)))


def stem_convolution(
    x: array,
    weight: array,
    *,
    bn_alpha: array | None = None,
    bn_beta: array | None = None,
    fuse_bn_relu: bool = False,
    d_start: int = 0,
    d_stop: int | None = None,
    mx: MlxRuntime | None = None,
) -> array:
    """Apply the fixed 3x7x7 stem with stride (1,2,2) and padding (1,3,3).

    The encoder supplies FP32 BDHWC (1 or 3 channels) input and either validated
    ``(64,3,7,7,3)`` weights or pre-transposed ``(3,3,7,7,64)`` weights. Output is
    ``(B, d_stop - d_start, ceil(H/2), ceil(W/2), 64)``.
    """
    runtime = import_mlx() if mx is None else mx
    batch, depth, height, width, c_in = x.shape
    if c_in not in (1, 3):
        raise ValueError(f"Expected stem input with 1 or 3 channels, got {c_in}")
    stop = depth if d_stop is None else d_stop
    if not (0 <= d_start < stop <= depth):
        raise ValueError(f"Invalid depth slab bounds [{d_start}, {stop}) for depth {depth}")
    out_depth = stop - d_start
    out_height, out_width = (height + 1) // 2, (width + 1) // 2
    prepared = (
        weight if weight.shape == (3, 3, 7, 7, 64) else prepare_stem_weight(weight, mx=runtime)
    )
    if fuse_bn_relu:
        if bn_alpha is None or bn_beta is None:
            raise ValueError("fuse_bn_relu requires bn_alpha and bn_beta")
        alpha_arr, beta_arr = bn_alpha, bn_beta
    else:
        alpha_arr, beta_arr = _dummy_bn_params()
    tiles_w = (out_width + 3) // 4
    tiles_h = (out_height + 3) // 4
    return _stem_kernel()(
        inputs=[x, prepared, alpha_arr, beta_arr],
        template=[
            ("B", batch),
            ("D", depth),
            ("H", height),
            ("W", width),
            ("OH", out_height),
            ("OW", out_width),
            ("C_IN", c_in),
            ("D_START", d_start),
            ("OD_OUT", out_depth),
            ("FUSE_BN_RELU", fuse_bn_relu),
        ],
        grid=(64 * tiles_w, 4 * tiles_h, batch * out_depth),
        threadgroup=(64, 4, 1),
        output_shapes=[(batch, out_depth, out_height, out_width, 64)],
        output_dtypes=[runtime.float32],
        stream=runtime.gpu,
    )[0]
