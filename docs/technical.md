# Merlin image-backbone technical record

## Reference and contracts

The reference is StanfordMIMI/Merlin commit
`e1552df771367aa2589ec7dcfd3151dc91f8ce74`. Its
[MONAI sequence](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/merlin/data/monai_transforms.py)
and [I3ResNet forward](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/merlin/models/i3res.py)
govern this image-only path. The source is MIT; its notice is retained in
`UPSTREAM_LICENSE`. The released checkpoint is
`i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt`,
from `stanfordmimi/Merlin` revision
`66dd07585de79e4d8d70d67806da88f3ccaa5a0c`. The publisher model card identifies MIT.
No weights or images are distributed with this package.

The oracle loads the unchanged `inflate.py` and `i3res.py`, creates torchvision's
ResNet152 with stage depths `(3,8,36,3)`, and strictly loads every
`encode_image.i3_resnet.*` tensor from the released state dictionary. This avoids
the factory's unrelated text-tower and ImageNet downloads. It executes
`ImageEmbedding=True` in evaluation/inference mode. Native conversion retains 775
FP32 convolution and frozen BatchNorm tensors, transposing convolution weights
from OIDHW to ODHWI; classifier and contrastive heads are omitted. Safe loading uses
`weights_only=True`, CPU placement and memory mapping. The configuration records
format, depths, dtype, input layout and source filename, without artifact hashes.

CT preparation loads NIfTI intensities including slope/intercept, establishes
orientation from the coded affine, reorients to RAS, resamples with MONAI
`Spacingd(pixdim=(1.5,1.5,3), mode="bilinear")`, clips/maps HU `[-1000,1000]` to
`[0,1]`, symmetrically pads with zero and center-crops to `(224,224,160)`. The
resampler retains its upstream defaults: border extrapolation, `align_corners=False`,
float64 resampling computation and float32 output. Padding occurs after scaling.
The tensor is `(B,1,H,W,D)`; the encoder permutes it to `(B,D,H,W,1)` and repeats
channels three times. No L2 normalization, projection, text or prediction head is
applied. Pooled features are the final spatial mean with shape `(1,B,2048)`.
The four post-ReLU grids are `(B,D,H,W,C)`.

A sidecar must establish CT and HU from acquisition/dataset metadata. Unknown
NIfTI spatial units need an explicit millimeter declaration. Conflicting units,
uncoded or conflicting geometry, shear, singular affines, nonfinite intensities
and non-3D inputs are refused. Prepared arrays preserve the original tensor API.
Direct NIfTI runs put geometry, version information and the transform sequence
in `features.json`. They retain only the CT, intensity and spatial unit fields
from the source metadata. The standalone preparation command records the source
name and full metadata in the sidecar associated with the prepared array.
An arbitrary `.npy` carries no preparation provenance.

### Tensor API

Use `load_encoder(bundle)` to reuse a converted bundle with MLX arrays.
`encoder.encode(volume)` accepts finite float32 `(B,1,H,W,D)` input. Its optional
`intervention` callback receives a stage name (`layer1` through `layer4`) and
the corresponding array. Each replacement must preserve shape and dtype.
For 224×224×160 input the spatial grids have the following sizes.

| Key | Depth | Height | Width | Channels |
| --- | ---: | ---: | ---: | ---: |
| `stage.0` | 80 | 56 | 56 | 256 |
| `stage.1` | 40 | 28 | 28 | 512 |
| `stage.2` | 20 | 14 | 14 | 1,024 |
| `stage.3` | 10 | 7 | 7 | 2,048 |

The file API computes the same encoder stages for both output selections.
`pooled` skips serialization of the four grids. The cohort loader checks the
bundle identity before each case and releases its encoder on close.


## Real CT inputs and preparation comparison

Checks on 2026-11-13 used Jakob Wasserthal's
[TotalSegmentator v2.0.1 subset](https://doi.org/10.5281/zenodo.10047263), licensed
CC BY 4.0. The publisher's `meta.csv` identifies CT studies. The distributed
volumes are already resampled to 1.5 mm isotropic spacing; their NIfTI unit field
is unknown, so dataset documentation supplies millimeters explicitly.

| Case | Distributed shape (H,W,D) | Orientation | Spacing (mm) |
| --- | --- | --- | --- |
| s0310 | 235×235×184 | RAS | 1.5×1.5×1.5 |
| s1366 | 333×333×336 | RAS | 1.5×1.5×1.5 |
| s0250 | 307×307×301 | RAS | 1.5×1.5×1.5 |
| s0310 lossless reorientation | 235×235×184 | LPS | 1.5×1.5×1.5 |
| s0310 every second slice | 235×235×92 | RAS | 1.5×1.5×3 |

The last two inputs are geometry derivatives of the same real CT, not additional
subjects. NiBabel's maintained reorientation and slicing operations preserve the
corresponding affine. These cases exercise axis flips, anisotropic resampling,
spatial padding and center cropping.

Reference execution used Python 3.11 and the upstream lock dependency versions:
Torch 2.1.2, torchvision 0.16.2,
MONAI 1.3.0, NiBabel 5.3.2 and NumPy 1.26.4. Its unchanged preprocessing ran on
the GB10 CPU with eight Torch threads. Candidate preparation used Python 3.13,
Torch 2.9.1, MONAI 1.6.1, NiBabel 5.4.2 and NumPy 2.3.5 on the Mac CPU. All five
prepared arrays matched exactly: maximum absolute error and normalized L2 error
were both zero. The lossless LPS derivative also matched the original RAS tensor
exactly. Preparation from an independently installed wheel matched the reference.
The CUDA reference environment below prepared all six network inputs identically
to the original CPU capture, with bitwise equality before either network ran.

## Numerical acceptance criteria

Criteria were recorded before real-input output comparison and retain the
existing encoder test's tolerances. Shapes and layouts must agree, dtype must be
float32, and every feature must be finite.

- Preprocessing: `rtol=0`, `atol=2e-6`, normalized L2 error at most `1e-6`.
- Pooled output: elementwise `rtol=2e-4`, `atol=2e-5`.
- Each spatial grid: elementwise `rtol=2e-4`,
  `atol=max(2e-5, 16*float32_epsilon*max(abs(reference)))`, and independently
  normalized L2 error below `1e-5`. The scale term bounds near-zero activation
  drift at the FP32 scale of that grid; the complete-grid bound prevents a
  permissive coordinate tolerance from accepting broad drift.

The real-input matrix contains the three canonical `(1,1,224,224,160)` inputs,
`(2,1,224,224,160)` combining s0310/s0250, a `(1,1,64,64,32)` central crop of s0310,
and a `(1,1,48,64,40)` central crop of s0250. Reduced shapes preserve the earlier
documented tensor-interface cases using real CT values. Other positive shapes
remain accepted by the tensor API, with qualification limited to the checked
matrix. Batch sizes beyond two have not been qualified here.

## Reproduce

Use a development checkout for the oracle harness; tools and tests are excluded
from distributions. Obtain the pinned upstream source and the licensed subset,
then extract only `s0310/ct.nii.gz`, `s1366/ct.nii.gz`, `s0250/ct.nii.gz` and the
publisher's `meta.csv` into `work/data`. Use the released checkpoint above.

```sh
uv venv --python 3.11 work/oracle
uv pip install --python work/oracle/bin/python \
  torch==2.1.2 torchvision==0.16.2 numpy==1.26.4 \
  monai==1.3.0 nibabel==5.3.2 pytest==9.1.1
work/oracle/bin/python tools/qualify.py reference \
  --upstream work/Merlin --checkpoint models/released.pt \
  --data work/data --output work/reference --threads 8
```

For the qualified CUDA comparison, use the port's pinned Torch 2.9.1 and
torchvision 0.24.1 versions. PyTorch's official CUDA 13.0 index supplies Python 3.13
Linux aarch64 wheels for both packages. The original CPU baseline above stays intact.
The [official version instructions](https://pytorch.org/get-started/previous-versions/)
give the matching pair:

```sh
uv venv --python 3.13 work/cuda-oracle
uv pip install --python work/cuda-oracle/bin/python \
  torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python work/cuda-oracle/bin/python \
  numpy==2.3.5 monai==1.6.1 nibabel==5.4.2 pytest==9.1.1
NVIDIA_TF32_OVERRIDE=0 work/cuda-oracle/bin/python tools/qualify.py reference --device cuda \
  --upstream work/Merlin --checkpoint models/released.pt \
  --data work/data --output work/cuda-reference --threads 8
```

This request disables TF32 and fails when CUDA is unavailable. Network execution
stays on the requested device; preprocessing and output capture use the CPU.

On Apple Silicon, install the candidate as in the README. For a developer comparison
with an independently converted bundle, install the pinned tools and compare all
five outputs of each case.

```sh
uv pip install --python .venv/bin/python --group dev
.venv/bin/python -m merlin_mlx.convert models/released.pt --output models/merlin-image-fp32
.venv/bin/python tools/qualify.py compare \
  --reference work/cuda-reference --weights models/merlin-image-fp32 \
  --output work/comparison.json
.venv/bin/python -m ruff check src tests tools
.venv/bin/python -m pyright --pythonpath .venv/bin/python
MERLIN_REFERENCE=work/Merlin MERLIN_CHECKPOINT=models/released.pt \
MERLIN_BUNDLE=models/merlin-image-fp32 MERLIN_REAL_REFERENCE=work/cuda-reference \
  .venv/bin/python -m pytest -q tests
uv build
```

To test a candidate wheel, install it with `medmlx[mcp]` in a fresh Python 3.13
environment. The wheel declares its `medmlx-core` dependency.

## Released-weight Metal comparison

Apple M5 Max, 128 GiB unified memory, macOS 27.2, MLX 0.32.5 and NumPy 2.3.5.
The qualified reference ran the unchanged pinned upstream source on NVIDIA GB10
using Python 3.13, Torch 2.9.1+cu130, torchvision 0.24.1, CUDA 13.0 and cuDNN 9.13.
Both cuDNN and matmul TF32 were disabled. Actual convolution and all six reference
network calls executed on `cuda:0` in FP32. The wheel advertises architectures
through compute 12.0 and warns about GB10's 12.1 capability; the full captures
completed on the requested CUDA device. The upstream
[image-embedding demo](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/documentation/inference.md)
uses CUDA. This qualification covers the measured CUDA runtime, rather than
asserting agreement across every upstream backend or dependency version.

All 30 comparisons pass the unchanged criteria: six pooled outputs and 24 spatial
grids. Shapes, array names and layouts agree; all features are finite float32.
The table gives maximum absolute error / normalized L2 error. Pooled L2 is
diagnostic only.

| Case | Pooled | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- | --- | --- |
| s0310 | 8.34e-07 / 5.39e-07 | 4.50e-06 / 7.66e-07 | 1.14e-05 / 1.53e-06 | 1.06e-05 / 2.01e-06 | 2.26e-05 / 1.87e-06 |
| s1366 | 1.07e-06 / 5.07e-07 | 4.43e-06 / 6.74e-07 | 1.03e-05 / 1.34e-06 | 6.50e-06 / 1.83e-06 | 2.24e-05 / 1.75e-06 |
| s0250 | 1.07e-06 / 4.03e-07 | 3.67e-06 / 4.92e-07 | 8.43e-06 / 1.04e-06 | 1.72e-05 / 1.48e-06 | 2.05e-05 / 1.50e-06 |
| batch2 | 1.07e-06 / 4.54e-07 | 4.50e-06 / 6.34e-07 | 1.14e-05 / 1.28e-06 | 1.72e-05 / 1.73e-06 | 2.26e-05 / 1.64e-06 |
| crop64 | 6.20e-06 / 1.34e-06 | 2.47e-06 / 4.72e-07 | 3.95e-06 / 7.68e-07 | 4.74e-06 / 1.38e-06 | 1.20e-05 / 1.79e-06 |
| crop48 | 4.77e-06 / 1.19e-06 | 1.68e-06 / 4.05e-07 | 3.04e-06 / 7.88e-07 | 3.92e-06 / 1.42e-06 | 1.00e-05 / 1.69e-06 |

### First-convolution correction

The original standard-MLX first convolution failed against both CPU and CUDA
references. A `(64,64,32)` real CT crop localized the initial rounding difference
to that convolution, amplified by frozen BatchNorm. Applying both BatchNorm
implementations to the same convolution output gave maximum absolute difference
`4.77e-7` and normalized L2 `5.82e-8`.

The fixed 3×7×7 stem now uses a native Metal kernel with FP32 fused multiply-adds
in channel, kernel-depth, kernel-height, kernel-width order. On the diagnostic
crop its raw convolution output equals the CUDA stem bit for bit. The installed
encoder then passes all five outputs for every case above. All remaining
convolutions retain standard `mx.conv3d`; no upstream MLX code is modified and no
network operation executes on Torch, NumPy or the CPU. Disabling MLX TF32 alone
did not fix the original result. Neither tolerances nor reference output values
were changed to obtain the pass.

### Preserved CPU baseline

The original implementation's comparison against the upstream-lock Torch 2.1.2
CPU FP32 execution is retained below. `P`/`F` applies the same criteria.

| Case | Pooled | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- | --- | --- |
| s0310 | 1.09e-05 / 7e-06 (P) | 0.000107 / 4.53e-06 (F) | 0.000278 / 1.29e-05 (F) | 0.000314 / 1.68e-05 (F) | 0.000299 / 2.15e-05 (F) |
| s1366 | 1.95e-05 / 8.58e-06 (P) | 0.000123 / 7.26e-06 (F) | 0.000368 / 2.27e-05 (F) | 0.000308 / 2.91e-05 (F) | 0.000395 / 2.81e-05 (F) |
| s0250 | 2.64e-05 / 9.63e-06 (P) | 0.000106 / 6.45e-06 (F) | 0.000263 / 2.22e-05 (F) | 0.000336 / 2.86e-05 (F) | 0.000407 / 3.02e-05 (F) |
| batch2 | 2.65e-05 / 8.83e-06 (P) | 0.000107 / 5.64e-06 (F) | 0.000278 / 1.86e-05 (F) | 0.000336 / 2.41e-05 (F) | 0.000409 / 2.75e-05 (F) |
| crop64 | 0.000135 / 2.75e-05 (F) | 9e-05 / 8.18e-06 (F) | 0.000203 / 2.29e-05 (F) | 0.000154 / 3.23e-05 (F) | 0.000348 / 3.96e-05 (F) |
| crop48 | 7.58e-05 / 2.08e-05 (P) | 7.25e-05 / 6.86e-06 (F) | 0.000156 / 2.45e-05 (F) | 0.000157 / 3.13e-05 (F) | 0.000257 / 3.05e-05 (F) |

Five of six pooled comparisons passed; all 24 spatial-grid comparisons failed.
The corrected stem's full-matrix diagnostic subsequently passed all six pooled
comparisons against that CPU capture, while all 24 spatial grids still failed.
CPU FP32 output parity is therefore unqualified. The CUDA results above do not
erase these backend differences.

A separate one-crop Torch 2.9.1 CPU float64 diagnostic located sensitivity to
FP32 reduction order: the original native FP32 stage errors were `1.51e-6` through
`5.13e-6` in normalized L2, compared with `8.00e-6` through `3.93e-5` for Torch
2.1.2 CPU FP32. Float64 was used only to investigate arithmetic, never to replace
the FP32 acceptance reference. The harness records both dtypes and supports
`reference --precision float64 --cases crop64` for that diagnostic.

## Measured cost of the correction

A synchronized paired benchmark on the Mac above used six alternating rounds,
three warm-up calls, a 0.2-second warm-up interval and a 0.2-second cooldown,
with exclusive benchmark GPU locking and `MLX_ENABLE_TF32=0` for both variants.
Each fresh process loaded an immutable installed wheel and the same s0310
`(1,1,224,224,160)` array before timing `encoder.encode`; model loading and CT
preparation were outside the measured call.

| Metric | Standard MLX stem | Corrected stem |
| --- | ---: | ---: |
| Warm encode | 192.243 ms | 287.558 ms |
| First encode after setup | 232.102 ms | 315.753 ms |
| Additional process peak footprint after setup | 5371.74 MB | 4502.17 MB |

Warm latency increased by 49.6% (paired ratio interval 1.45–1.51 at 97%
confidence). The footprint metric is the process-footprint increase after setup,
not peak MLX allocation or total process memory. The benchmark exited with status
1 for the latency regression. Correctness comes
from the independent per-output qualification above, rather than a benchmark
parity receipt.

## Staged evaluation

The encoder evaluates the stem and each bottleneck of the two largest stages
before building the next, and the two deeper stages once each. A reusable
encoder compiles the stem and every bottleneck separately in place of one
compiled graph. The operations are unchanged, and the pooled vector and all
four stage grids were bit-identical for both loading modes.

Measured on an Apple M5 Max with MLX 0.32.5 on one 224×224×160 volume prepared
from a public abdominal CT. Each time is the best of three warm `encode` calls,
and each peak is the MLX allocator peak after a reset before the call,
including the resident weights.

| Encoder | Peak MLX before → after (GB) | Warm encode before → after (ms) |
| :--- | ---: | ---: |
| Runner (`prepare_for_reuse=False`) | 2.616 → 1.826 | 305 → 318 |
| Reusable (`prepare_for_reuse=True`) | 3.460 → 2.724 | 263 → 275 |

## Earlier prepared-tensor integration checks

Wheels and source distributions for Merlin, MedMLX and its core were built and
inspected: runtime source, metadata, README and required notices only; no tests,
tools, agent instructions, images or weights. A fresh Python 3.13 environment
installed all three wheels, with MCP/preparation/conversion extras and no editable
imports. Imports resolved under that environment's site-packages. From outside
the checkouts, CT preparation matched the upstream tensor exactly. Installed
conversion produced the same 775 tensors as development conversion, with exact
array equality.

Real canonical CTs ran through supervised Python (s0310), CLI (s1366) and stdio
MCP (s0250). Each path exercised discovery, description, readiness and output
handling. `features.npz` held exactly pooled and four stage arrays, with expected
float32 shapes/layouts; `features.json` equalled returned details, and returned
paths were absolute. Unmanaged weight revisions were null. Python/MCP
cancellation stopped running real-CT workers; CLI SIGINT after child-worker
startup returned 130 without a traceback. Cancellation was exercised before
completion, including worker startup, without claiming a specific network layer
had executed. Cancelled jobs left no feature outputs. All 15 feature comparisons
from these three installed interface runs pass the CUDA FP32 criteria above.

## Direct CT and cohort checks

Using MLX 0.32.5 and medmlx-core 0.3.6 on an M5 Max, the direct NIfTI path
matched the saved prepared-tensor path exactly for all five arrays on each of
s0310, s1366 and s0250. The shared encoder uses packed weights and compiled
blocks. Both paths met the CUDA FP32 criteria above. The table gives the
largest errors across the three scans against the same reference captures.

| Path | Pooled max absolute error | Grid max absolute error | Grid max relative L2 | Peak MLX memory |
| :--- | ---: | ---: | ---: | ---: |
| Single CT | 1.073 × 10⁻⁶ | 2.265 × 10⁻⁵ | 2.006 × 10⁻⁶ | 1.47 GB |
| Shared encoder | 1.311 × 10⁻⁶ | 3.433 × 10⁻⁵ | 2.345 × 10⁻⁶ | 1.89 GB |

The peak is the largest MLX allocation reported by `mx.get_peak_memory()`
after resetting the counter before each file-based call, in decimal GB.
It includes resident encoder weights and excludes CPU storage and the OS.
The earlier encoder-only measurements above used a different runtime snapshot.

| Saved output for one CT | All features | Pooled only |
| :--- | ---: | ---: |
| Archive size, bytes | 341,206,242 | 8,458 |
| Pooled shape | (1, 1, 2048) | (1, 1, 2048) |

The cohort's pooled-only values matched its full output exactly. A fresh
Python 3.13 installation with MedMLX 0.13.1 ran direct NIfTI through the CLI
and stdio MCP server. A supervised cohort returned two valid vectors and an
input error for an intervening case with incorrect modality.

## Reproduce the showcase

The projections use [TotalSegmentator v2.0.1](https://doi.org/10.5281/zenodo.10047263)
case s1366 by Jakob Wasserthal ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Use the CT metadata described in the README and save the full output from
the same scan. From the project root, run the following commands.

```sh
python -m merlin_mlx.prepare work/data/s1366/ct.nii.gz --metadata work/ct.json --output work/s1366.npy
python -c 'from merlin_mlx import run; run(input_path="work/s1366.npy", output_dir="work/features")'
uv run --script docs/render.py work/s1366.npy work/features/features.npz work/figures
```

The left panel projects the maximum CT value over a 120 mm coronal slab,
windowed from −100 to 1,000 HU. The center and right panels project
zero-based channels 89 and 47 from `stage.0` over the corresponding slab
of the native grid. Each channel uses its own 25th to 99.9th percentile
display range, linear interpolation and a cosine taper at the boundary.
The colors show activation strength within each channel. The native grids
have no patient-space registration. Add `--movie` with FFmpeg available to
rotate the two feature volumes through ±21 degrees at 20 frames per second.
