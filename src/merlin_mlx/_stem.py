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

constexpr int PATCH_ELEMS = 3 * 13 * 13;
threadgroup float patch[PATCH_ELEMS];
for (int idx = int(tid); idx < PATCH_ELEMS; idx += 256) {
    int lx = idx % 13;
    int ly = (idx / 13) % 13;
    int lz = idx / (13 * 13);
    int z = od + lz - 1;
    int y = 2 * int(oh0) + ly - 3;
    int xx = 2 * int(ow0) + lx - 3;
    float val = 0.0f;
    if (z >= 0 && z < int(D) && y >= 0 && y < int(H) && xx >= 0 && xx < int(W)) {
        val = x[(((size_t)batch * D + z) * H + y) * W + xx];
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
                int p0 = (kd * 13 + py) * 13 + kw;
                acc0 = metal::fma(patch[p0], weight, acc0);
                acc1 = metal::fma(patch[p0 + 2], weight, acc1);
                acc2 = metal::fma(patch[p0 + 4], weight, acc2);
                acc3 = metal::fma(patch[p0 + 6], weight, acc3);
            }
        }
    }
}

float accs[4] = {acc0, acc1, acc2, acc3};
for (int dx = 0; dx < 4; ++dx) {
    int ow = int(ow0) + dx;
    if (ow < int(OW)) {
        float v = accs[dx] * bn_alpha[co] + bn_beta[co];
        v = metal::isnan(v) ? v : metal::max(v, 0.0f);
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
    )


def prepare_stem_weight(weight: array, *, mx: MlxRuntime) -> array:
    """Transpose ``(64,3,7,7,3)`` stem weights to contiguous ``(3,3,7,7,64)``."""
    return mx.contiguous(mx.transpose(weight, (4, 1, 2, 3, 0)))


def stem_convolution(
    x: array,
    weight: array,
    *,
    bn_alpha: array,
    bn_beta: array,
    d_start: int,
    d_stop: int,
    mx: MlxRuntime,
) -> array:
    """Apply the fixed 3x7x7 stem, its BatchNorm and ReLU to output depths d_start to d_stop.

    The stride is (1,2,2) and the padding (1,3,3). ``x`` is FP32 ``(B,D,H,W,1)``;
    its channel stands for the three equal channels of the upstream input.
    ``weight`` comes from :func:`prepare_stem_weight`. Output is
    ``(B, d_stop - d_start, ceil(H/2), ceil(W/2), 64)``.
    """
    batch, depth, height, width, _ = x.shape
    out_depth = d_stop - d_start
    out_height, out_width = (height + 1) // 2, (width + 1) // 2
    tiles_w = (out_width + 3) // 4
    tiles_h = (out_height + 3) // 4
    return _stem_kernel()(
        inputs=[x, weight, bn_alpha, bn_beta],
        template=[
            ("B", batch),
            ("D", depth),
            ("H", height),
            ("W", width),
            ("OH", out_height),
            ("OW", out_width),
            ("D_START", d_start),
            ("OD_OUT", out_depth),
        ],
        grid=(64 * tiles_w, 4 * tiles_h, batch * out_depth),
        threadgroup=(64, 4, 1),
        output_shapes=[(batch, out_depth, out_height, out_width, 64)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]
