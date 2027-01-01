# Technical notes

These notes cover the pinned upstream reference, the input and tensor
contracts, and the parity and memory measurements against upstream PyTorch.
The [README](../README.md) covers usage. Commands to reproduce start at
[Reproduce](#reproduce).

## Reference and contracts

### Upstream reference

- **Source:** StanfordMIMI/Merlin commit
  `e1552df771367aa2589ec7dcfd3151dc91f8ce74`. Its
  [MONAI sequence](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/merlin/data/monai_transforms.py)
  and [I3ResNet forward](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/merlin/models/i3res.py)
  govern this image-only path. The source is MIT; its notice is retained in
  `UPSTREAM_LICENSE`.
- **Image-text checkpoint:**
  `i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt`
  from `stanfordmimi/Merlin` revision
  `66dd07585de79e4d8d70d67806da88f3ccaa5a0c`.
- **Five-year checkpoint:**
  `resnet_clinical_longformer_five_year_disease_prediction.pt` from the same
  revision.
- **Licenses:** the publisher model card identifies MIT. No weights or images
  are distributed with this package.

### Conversion

- **Oracle:** loads the unchanged `inflate.py` and `i3res.py`, creates
  torchvision's ResNet152 with stage depths `(3,8,36,3)` and strictly loads
  every `encode_image.i3_resnet.*` tensor from the released state dictionary.
  This avoids the factory's unrelated text-tower and ImageNet downloads. It
  executes `PhenotypeCls=True` in evaluation mode and captures the
  `ImageEmbedding=True` features from the same global average pool.
- **Backbone:** native conversion writes 775 FP32 convolution and frozen
  BatchNorm tensors to `model.safetensors`, transposing convolution weights
  from OIDHW to ODHWI.
- **Classifier:** written to `classifier.safetensors` as a dense
  `(classes,2048)` layer. The contrastive head is omitted.
- **Loading:** `weights_only=True`, CPU placement and memory mapping. The
  configuration records format, depths, classifier outputs, dtype, input
  layout and source filename, without artifact hashes.

### Five-year model

The five-year checkpoint is a bare image-tower state dictionary. Upstream loads
it strictly into `encode_image.i3_resnet` with `FiveYearPred=True`, and the
converter accepts it in that form. Its 775 backbone tensors all differ from the
image-text checkpoint, so it is a separate bundle. Its contrastive head is
identical and omitted. Each runner refuses a bundle whose classifier belongs to
the other model. The six outputs follow the disease order in upstream
[`documentation/demo.py`](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/documentation/demo.py):
cardiovascular disease, ischemic heart disease, hypertension, diabetes mellitus,
chronic kidney disease and osteoporosis.

### CT preparation and outputs

1. Load NIfTI intensities including slope/intercept, establish orientation
   from the coded affine and reorient to RAS.
2. Resample with MONAI `Spacingd(pixdim=(1.5,1.5,3), mode="bilinear")`. The
   resampler keeps its upstream defaults: border extrapolation,
   `align_corners=False`, float64 computation and float32 output.
3. Clip HU to `[-1000,1000]` and map to `[0,1]`.
4. Pad symmetrically with zero and center-crop to `(224,224,160)`. Padding
   occurs after scaling.

Shapes and outputs:

- **Input tensor:** `(B,1,H,W,D)`. The encoder permutes it to `(B,D,H,W,1)` and
  repeats channels three times. No L2 normalization, projection or text head
  is applied.
- **Pooled features:** final spatial mean, shape `(1,B,2048)`.
- **Stage grids:** the four post-ReLU grids are `(B,D,H,W,C)`.
- **Phenotype probabilities:** sigmoid of the classifier applied to the pooled
  features, shape `(B,1692)`, in the row order of upstream
  [`documentation/phenotypes.csv`](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/documentation/phenotypes.csv).
  The package ships that table unchanged.
- **Five-year probabilities:** the same sigmoid over the six-output
  classifier, shape `(B,6)`.

### Input validation and provenance

- **Required metadata:** a sidecar must establish CT and HU from
  acquisition or dataset metadata. Unknown NIfTI spatial units need an explicit
  millimeter declaration.
- **Refused inputs:** conflicting units, uncoded or conflicting geometry, shear,
  singular affines, nonfinite intensities and non-3D inputs. The unreleased
  development version also refuses a prepared `.npy` with values outside `[0,1]`,
  such as raw HU.
- **Direct NIfTI runs:** `features.json` holds geometry, version information
  and the transform sequence, plus only the CT, intensity and spatial unit
  fields from the source metadata.
- **Standalone preparation:** the sidecar of the prepared array records the
  source name and full metadata. An arbitrary `.npy` carries no preparation
  provenance.
- **Prepared arrays:** preserve the original tensor API.

### Tensor API

Use `load_encoder(bundle)` to reuse a converted bundle with MLX arrays.
`encoder.encode(volume)` accepts finite float32 `(B,1,H,W,D)` input. Its optional
`intervention` callback receives a stage name (`layer1` through `layer4`) and
the corresponding array. Each replacement must preserve shape and dtype.
For 224×224×160 input the stage grids have these sizes.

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

Preparation matches the upstream tensor exactly on all five test inputs. The
inputs come from Jakob Wasserthal's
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

| | Python | Torch | MONAI | NiBabel | NumPy | Device |
| --- | --- | --- | --- | --- | --- | --- |
| Reference (upstream lock, unchanged preprocessing) | 3.11 | 2.1.2 (torchvision 0.16.2) | 1.3.0 | 5.3.2 | 1.26.4 | GB10 CPU, eight Torch threads |
| Candidate | 3.13 | 2.9.1 | 1.6.1 | 5.4.2 | 2.3.5 | Mac CPU |

All five prepared arrays match exactly: maximum absolute error and normalized
L2 error are both zero. The lossless LPS derivative also matches the original
RAS tensor exactly, and preparation from an independently installed wheel
matches the reference. The CUDA reference environment below prepared all six
network inputs identically to the original CPU capture, with bitwise equality
before either network ran.

## Numerical acceptance criteria

Shapes and layouts must agree, dtype must be float32, and every feature must be
finite. The tolerances were set before the real-input comparison and match the
encoder test.

- Preprocessing: `rtol=0`, `atol=2e-6`, normalized L2 error at most `1e-6`.
- Pooled output and classifier probabilities: elementwise `rtol=2e-4`, `atol=2e-5`.
- Each spatial grid: elementwise `rtol=2e-4`,
  `atol=max(2e-5, 16*float32_epsilon*max(abs(reference)))`, and independently
  normalized L2 error below `1e-5`. The scale term bounds near-zero activation
  drift at the FP32 scale of that grid; the complete-grid bound prevents a
  permissive coordinate tolerance from accepting broad drift.

The real-input matrix:

- three canonical `(1,1,224,224,160)` inputs (s0310, s1366, s0250);
- `batch2`: `(2,1,224,224,160)` combining s0310 and s0250;
- `crop64`: `(1,1,64,64,32)` central crop of s0310;
- `crop48`: `(1,1,48,64,40)` central crop of s0250.

Other positive shapes remain accepted by the tensor API, with qualification
limited to this matrix. Batch sizes beyond two have not been qualified.

## Reproduce

Use a development checkout for the oracle harness; tools and tests are excluded
from distributions. Inputs to fetch first:

- **Image tests:** the pinned upstream source and the licensed subset. Extract
  only `s0310/ct.nii.gz`, `s1366/ct.nii.gz`, `s0250/ct.nii.gz` and the
  publisher's `meta.csv` into `work/data`. Use the released checkpoint above.
- **Text tests:** `tokenizer.json` from `allenai/longformer-base-4096` into
  `work/longformer-base-4096`, and the tokenizer files of
  `yikuan8/Clinical-Longformer` into `work/Clinical-Longformer`, at the
  revisions above.
- **Report tests:** `resnet_gpt2_best_stanford_report_generation_average_mtl.pt`
  into `models/`, and RadLLaMA-7b's `tokenizer.model`, `config.json` and
  `generation_config.json` into `work/RadLLaMA-7b`, at the revisions above.

CPU reference (Python 3.11, upstream lock versions):

```sh
uv venv --python 3.11 work/oracle
uv pip install --python work/oracle/bin/python \
  torch==2.1.2 torchvision==0.16.2 numpy==1.26.4 \
  monai==1.3.0 nibabel==5.3.2 pytest==9.1.1
work/oracle/bin/python tools/qualify.py reference \
  --upstream work/Merlin --checkpoint models/released.pt \
  --data work/data --output work/reference --threads 8
```

CUDA reference, the qualified comparison. It uses Torch 2.9.1 and torchvision
0.24.1, the versions behind the measurements below. PyTorch's official CUDA 13.0 index supplies Python 3.13
Linux aarch64 wheels for both (see the
[official version instructions](https://pytorch.org/get-started/previous-versions/)):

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

Apple Silicon comparison: install the candidate as in the README, then install
the pinned tools, convert the bundles independently and compare all five outputs
of each case.

```sh
uv pip install --python .venv/bin/python --group dev
.venv/bin/python -m merlin_mlx.convert models/released.pt --output models/merlin-image-fp32
.venv/bin/python tools/qualify.py compare \
  --reference work/cuda-reference --weights models/merlin-image-fp32 \
  --output work/comparison.json
.venv/bin/python -m ruff check src tests tools
.venv/bin/python -m pyright --pythonpath .venv/bin/python
.venv/bin/python -m merlin_mlx.convert models/released.pt \
  --tokenizer work/longformer-base-4096/tokenizer.json --output models/merlin-text-fp32
.venv/bin/python -c "from transformers import LlamaTokenizerFast as T; T(
  vocab_file='work/RadLLaMA-7b/tokenizer.model', legacy=False, add_bos_token=True,
  add_eos_token=False, pad_token='<unk>', add_prefix_space=True, from_slow=True,
  ).backend_tokenizer.save('work/radllama-tokenizer.json')"
.venv/bin/python -m merlin_mlx.convert \
  models/resnet_gpt2_best_stanford_report_generation_average_mtl.pt \
  --tokenizer work/radllama-tokenizer.json --dtype float32 --output models/merlin-report-fp32
MERLIN_REFERENCE=work/Merlin MERLIN_CHECKPOINT=models/released.pt \
MERLIN_FIVE_YEAR_CHECKPOINT=models/resnet_clinical_longformer_five_year_disease_prediction.pt \
MERLIN_BUNDLE=models/merlin-image-fp32 MERLIN_REAL_REFERENCE=work/cuda-reference \
MERLIN_TEXT_TOKENIZER=work/Clinical-Longformer MERLIN_TEXT_BUNDLE=models/merlin-text-fp32 \
MERLIN_REPORT_TOKENIZER=work/RadLLaMA-7b MERLIN_REPORT_BUNDLE=models/merlin-report-fp32 \
MERLIN_REPORT_CHECKPOINT=models/resnet_gpt2_best_stanford_report_generation_average_mtl.pt \
MERLIN_REPORT_CT=work/data/s0310/ct.nii.gz \
  .venv/bin/python -m pytest -q tests
uv build
```

To test a candidate wheel, install it with `medmlx[mcp]` in a fresh Python 3.13
environment. The wheel declares its `medmlx-core` dependency.

## Image encoder parity against CUDA

The MLX encoder meets the acceptance criteria on all 30 comparisons (six pooled
outputs and 24 spatial grids). The qualification covers the CUDA runtime below,
not every upstream backend or dependency version.

| | Candidate | Reference |
| --- | --- | --- |
| Hardware | Apple M5 Max, 128 GiB | NVIDIA GB10 |
| Software | macOS 27.2, MLX 0.32.5, NumPy 2.3.5 | Python 3.13, Torch 2.9.1+cu130, torchvision 0.24.1, CUDA 13.0, cuDNN 9.13 |
| Precision | MLX FP32 | FP32; cuDNN and matmul TF32 disabled |

The reference ran the unchanged pinned upstream source. Convolution and all six
network calls executed on `cuda:0`. The wheel advertises architectures through
compute 12.0 and warns about GB10's 12.1 capability; the full captures completed
on the requested CUDA device. The upstream
[image-embedding demo](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/documentation/inference.md)
also uses CUDA.

Each cell is maximum absolute error / normalized L2 error. Pooled L2 is
diagnostic only.

| Case | Pooled | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- | --- | --- |
| s0310 | 8.34e-07 / 5.39e-07 | 4.50e-06 / 7.66e-07 | 1.14e-05 / 1.53e-06 | 1.06e-05 / 2.01e-06 | 2.26e-05 / 1.87e-06 |
| s1366 | 1.07e-06 / 5.07e-07 | 4.43e-06 / 6.74e-07 | 1.03e-05 / 1.34e-06 | 6.50e-06 / 1.83e-06 | 2.24e-05 / 1.75e-06 |
| s0250 | 1.07e-06 / 4.03e-07 | 3.67e-06 / 4.92e-07 | 8.43e-06 / 1.04e-06 | 1.72e-05 / 1.48e-06 | 2.05e-05 / 1.50e-06 |
| batch2 | 1.07e-06 / 4.54e-07 | 4.50e-06 / 6.34e-07 | 1.14e-05 / 1.28e-06 | 1.72e-05 / 1.73e-06 | 2.26e-05 / 1.64e-06 |
| crop64 | 6.20e-06 / 1.34e-06 | 2.47e-06 / 4.72e-07 | 3.95e-06 / 7.68e-07 | 4.74e-06 / 1.38e-06 | 1.20e-05 / 1.79e-06 |
| crop48 | 4.77e-06 / 1.19e-06 | 1.68e-06 / 4.05e-07 | 3.04e-06 / 7.88e-07 | 3.92e-06 / 1.42e-06 | 1.00e-05 / 1.69e-06 |

### Stem convolution kernel

The fixed 3×7×7 stem uses a native Metal kernel with FP32 fused multiply-adds in
channel, kernel-depth, kernel-height, kernel-width order. The standard
`mx.conv3d` stem failed against both the CPU and CUDA references. On a
`(64,64,32)` real CT crop the initial rounding difference sat in that
convolution, amplified by frozen BatchNorm; both BatchNorm implementations
applied to the same convolution output differ by at most `4.77e-7` (normalized
L2 `5.82e-8`). Disabling MLX TF32 alone did not fix it.

- On that crop the kernel's raw convolution output equals the CUDA stem bit for
  bit, and the installed encoder passes all five outputs for every case above.
- All other convolutions use standard `mx.conv3d`. No upstream MLX code is
  modified, and no network operation executes on Torch, NumPy or the CPU.
- Tolerances and reference output values are unchanged.

### CPU FP32 comparison

CPU FP32 output parity is unqualified: against upstream-lock Torch 2.1.2 CPU FP32,
five of six pooled comparisons pass and all 24 spatial grids fail. `P`/`F` marks pass or fail
under the same criteria, with the original FP32 stem.

| Case | Pooled | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- | --- | --- |
| s0310 | 1.09e-05 / 7e-06 (P) | 0.000107 / 4.53e-06 (F) | 0.000278 / 1.29e-05 (F) | 0.000314 / 1.68e-05 (F) | 0.000299 / 2.15e-05 (F) |
| s1366 | 1.95e-05 / 8.58e-06 (P) | 0.000123 / 7.26e-06 (F) | 0.000368 / 2.27e-05 (F) | 0.000308 / 2.91e-05 (F) | 0.000395 / 2.81e-05 (F) |
| s0250 | 2.64e-05 / 9.63e-06 (P) | 0.000106 / 6.45e-06 (F) | 0.000263 / 2.22e-05 (F) | 0.000336 / 2.86e-05 (F) | 0.000407 / 3.02e-05 (F) |
| batch2 | 2.65e-05 / 8.83e-06 (P) | 0.000107 / 5.64e-06 (F) | 0.000278 / 1.86e-05 (F) | 0.000336 / 2.41e-05 (F) | 0.000409 / 2.75e-05 (F) |
| crop64 | 0.000135 / 2.75e-05 (F) | 9e-05 / 8.18e-06 (F) | 0.000203 / 2.29e-05 (F) | 0.000154 / 3.23e-05 (F) | 0.000348 / 3.96e-05 (F) |
| crop48 | 7.58e-05 / 2.08e-05 (P) | 7.25e-05 / 6.86e-06 (F) | 0.000156 / 2.45e-05 (F) | 0.000157 / 3.13e-05 (F) | 0.000257 / 3.05e-05 (F) |

With the Metal stem kernel, all six pooled comparisons pass against that CPU
capture and all 24 spatial grids still fail.

A one-crop Torch 2.9.1 CPU float64 diagnostic shows the sensitivity to FP32
reduction order. Normalized L2 stage errors were `1.51e-6` through `5.13e-6` for
the native FP32 stem against float64, and `8.00e-6` through `3.93e-5` for Torch
2.1.2 CPU FP32. Float64 serves only this diagnostic, never as the FP32 acceptance
reference. The harness records both dtypes and supports
`reference --precision float64 --cases crop64`.

## Stem kernel cost

The Metal stem kernel raises warm encode latency by 49.6% (paired ratio interval
1.45–1.51 at 97% confidence) and lowers additional process footprint.

- **Method:** synchronized paired benchmark on the M5 Max, six alternating
  rounds, three warm-up calls, 0.2 s warm-up interval and 0.2 s cooldown,
  exclusive GPU locking and `MLX_ENABLE_TF32=0` for both variants.
- **Timed call:** `encoder.encode` on the s0310 `(1,1,224,224,160)` array in a
  fresh process with an immutable installed wheel. Model loading and CT
  preparation are outside it.

| Metric | Standard MLX stem | Corrected stem |
| --- | ---: | ---: |
| Warm encode | 192.243 ms | 287.558 ms |
| First encode after setup | 232.102 ms | 315.753 ms |
| Additional process peak footprint after setup | 5371.74 MB | 4502.17 MB |

The footprint row is the process-footprint increase after setup, not peak MLX
allocation or total process memory. Correctness comes from the per-output
qualification above.

## Staged evaluation

Staged evaluation lowers peak MLX memory by 0.7 to 0.8 GB for a warm-encode cost
of about 12 ms (table below). The encoder evaluates the stem and each bottleneck
of the two largest stages before building the next, and the two deeper stages
once each. A reusable encoder compiles the stem and every bottleneck separately
instead of one graph. The pooled vector and all four stage grids are
bit-identical for both loading modes.

Measured on an M5 Max with MLX 0.32.5 on one 224×224×160 volume from a public
abdominal CT. Each time is the best of three warm `encode` calls. Each peak is
the MLX allocator peak after a reset before the call, including resident weights.

| Encoder | Peak MLX before → after (GB) | Warm encode before → after (ms) |
| :--- | ---: | ---: |
| Runner (`prepare_for_reuse=False`) | 2.616 → 1.826 | 305 → 318 |
| Reusable (`prepare_for_reuse=True`) | 3.460 → 2.724 | 263 → 275 |

## Installed-wheel checks

Wheels built for Merlin, MedMLX and its core hold runtime source, metadata, the
README and required notices only: no tests, tools, agent instructions, images or
weights. They were installed in a fresh Python 3.13 environment with the
MCP, preparation and conversion extras and no editable imports.

- **Preparation:** from outside the checkouts, CT preparation matches the
  upstream tensor exactly.
- **Conversion:** installed conversion produces the same 775 tensors as
  development conversion, with exact array equality.
- **Interfaces:** real canonical CTs ran through supervised Python (s0310), CLI
  (s1366) and stdio MCP (s0250), covering discovery, description, readiness and
  output handling. All 15 feature comparisons pass the CUDA FP32 criteria above.
- **Outputs:** `features.npz` holds exactly the pooled and four stage arrays
  with the expected float32 shapes and layouts. `features.json` equals the
  returned details, returned paths are absolute, and unmanaged weight revisions
  are null.
- **Cancellation:** Python and MCP cancellation stop running real-CT workers.
  CLI SIGINT after child-worker startup returns 130 without a traceback.
  Cancelled jobs leave no feature outputs.

## Direct CT and cohort

On an M5 Max with MLX 0.32.5 and medmlx-core 0.3.6, the direct NIfTI path
matches the saved prepared-tensor path exactly for all five arrays on each of
s0310, s1366 and s0250. Both paths meet the CUDA FP32 criteria above. The shared
encoder (cohort path) uses packed weights and compiled blocks. The table gives
the largest errors across the three scans against the same reference captures.

| Path | Pooled max absolute error | Grid max absolute error | Grid max relative L2 | Peak MLX memory |
| :--- | ---: | ---: | ---: | ---: |
| Single CT | 1.073 × 10⁻⁶ | 2.265 × 10⁻⁵ | 2.006 × 10⁻⁶ | 1.47 GB |
| Shared encoder | 1.311 × 10⁻⁶ | 3.433 × 10⁻⁵ | 2.345 × 10⁻⁶ | 1.89 GB |

Peak MLX memory is the largest allocation reported by `mx.get_peak_memory()`
after resetting the counter before each file-based call, in decimal GB. It
includes resident encoder weights and excludes CPU storage and the OS. The
encoder-only measurements above used a different runtime snapshot.

| Saved output for one CT | All features | Pooled only |
| :--- | ---: | ---: |
| Archive size, bytes | 341,206,242 | 8,458 |
| Pooled shape | (1, 1, 2048) | (1, 1, 2048) |

Cohort pooled-only values match the full output exactly. A fresh Python 3.13
installation with MedMLX 0.13.1 ran direct NIfTI through the CLI and stdio MCP
server. A supervised cohort returned two valid vectors and an input error for an
intervening case with incorrect modality.

## Phenotype comparison

The reference ran the pinned upstream `PhenotypeCls=True` forward with Torch 2.9.1
on the M5 Max CPU in FP32, using eight threads and the released checkpoint. Both
implementations received the same tensor prepared by `merlin_mlx.prepare`. The
scans were [AMOS22](https://zenodo.org/records/7262581) validation CT `amos_0008`
and [HCC-TACE-Seg](https://doi.org/10.7937/TCIA.5FNA-0924) `HCC_063`. The
classifier column applies the upstream classifier module to the MLX pooled
features, isolating the new layer from backbone differences.

| Scan | Pooled max absolute error | Phenotype max absolute error | Classifier alone | Shared top-10 phenotypes |
| :--- | ---: | ---: | ---: | ---: |
| `HCC_063` | 1.31 × 10⁻⁶ | 1.04 × 10⁻⁶ | 5.96 × 10⁻⁸ | 10 |
| `amos_0008` | 1.55 × 10⁻⁶ | 3.73 × 10⁻⁷ | 2.98 × 10⁻⁸ | 10 |

The two released-checkpoint synthetic volumes in `tests/test_encoder.py` also meet
the phenotype criterion against the same upstream forward. The classifier raises
peak MLX memory from 1.466 to 1.480 GB for one `HCC_063` run and from 1.892 to
1.906 GB for the shared encoder across both scans.

## Five-year prediction comparison

The reference ran the pinned upstream `FiveYearPred=True` forward with the
five-year checkpoint, under the same Torch, thread and input conditions as the
phenotype comparison. The probability column compares the values written to
`predictions.json` by `merlin_mlx.five_year.run`.

| Scan | Pooled max absolute error | Probability max absolute error |
| :--- | ---: | ---: |
| `HCC_063` | 1.43 × 10⁻⁶ | 5.97 × 10⁻⁸ |
| `amos_0008` | 1.31 × 10⁻⁶ | 2.06 × 10⁻⁷ |

The two released-checkpoint synthetic volumes and a seeded batch of two in
`tests/test_encoder.py` met the same criteria. Peak MLX memory was 1.467 GB for
one `HCC_063` run and 1.892 GB for the shared encoder across both scans.

## Report text encoder

Upstream
[`TextEncoder`](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/merlin/models/build.py)
lowercases each report, joins nltk's `wordpunct_tokenize` runs with spaces,
tokenizes with yikuan8/Clinical-Longformer (truncation at 1,024 tokens, padding to
the longest text), runs the Longformer and projects the start token's final state
from 768 to 512 values. `MerlinArchitecture` divides it by its L2 norm. The image
side applies `contrastive_head`, a 1x1x1 convolution from 2,048 to 512 channels, to
the pooled features and normalizes the result the same way.

Differences in the port:

- **No padding:** each text is encoded alone.
- **Local attention only:** Merlin passes no global attention mask, so a token
  sees keys at most 256 positions away (`attention_window` 512). A band mask on
  MLX's scaled-dot-product attention reproduces it. Upstream's padding to a
  multiple of the window adds only masked keys.
- **Omitted:** the global-attention projections and pooler are unused. The
  `logit_scale` parameter is unused because the runner reports cosine
  similarity.
- **Arithmetic:** queries are divided by 8 before the product, as in Longformer.
  GELU is the exact erf form.

Conversion with `--tokenizer` writes `text.safetensors` (197 tensors),
`projection.safetensors` (text `linear_layer` and image `contrastive_head` as dense
layers) and the given `tokenizer.json`. The shipped tokenizer is that of
`allenai/longformer-base-4096` at revision
`301e6a42cb0d9976a6d6a26a079fef81c18aa895`. Its vocabulary of 50,265 entries and
49,992 merges equal those of `yikuan8/Clinical-Longformer` at revision
`5e2ebe8f6e98d4751eaf71a8514e0edbe73989a2`.

`tests/test_text.py` runs upstream `TextEncoder.forward` unchanged with a local
Longformer and the Clinical-Longformer tokenizer. A seeded two-layer model with an
8-token window exercises the band on every text through conversion and the runner.
The released weights were compared on the upstream demo report, a written HCC
report, two prompts and two long reports of 872 and 1,024 (truncated) tokens.
Token IDs match exactly and the largest embedding difference is 1.99 × 10⁻⁷.
Both tests use the pooled-output criterion above.

For real CT, `merlin` wrote pooled features for `HCC_063` and `amos_0008`, and
`merlin-text` scored the two reports and six prompts against them. The HCC report
was written for this comparison and the demo report is upstream's example. The
reference ran the pinned I3ResNet image-text forward and `TextEncoder` with the
released checkpoint on the M5 Max CPU in FP32. Similarity columns are cosine
scores.

| Scan | Image embedding max absolute error | Similarity max absolute error | HCC report | Demo report |
| :--- | ---: | ---: | ---: | ---: |
| `HCC_063` | 1.97 × 10⁻⁷ | 6.11 × 10⁻⁷ | 0.547 | −0.223 |
| `amos_0008` | 1.26 × 10⁻⁷ | 5.26 × 10⁻⁷ | −0.000 | 0.186 |

Peak MLX memory for the eight texts and one scan was 0.72 GB in 0.2.2 and is 0.59 GB
in the unreleased development version. With two of the eight texts replaced by long
reports of 646 and 1,024 tokens, the peak falls from 1.21 to 0.64 GB.

## Report generation

Upstream
[`Clip3DForTextGeneration`](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/merlin/models/radiology_report_generation.py)
runs the I3ResNet from `conv1` through `layer4`, flattens the final grid's depth,
height and width into image tokens (490 for a 224×224×160 scan) and maps each from
2,048 to 4,096 values with a linear adapter. RadLLaMA-7b, a LLaMA-2 7B decoder with
LoRA (rank 512, alpha 16) on its query and value projections, reads the image
tokens followed by "Generate a radiology report for <organ system>###\n" without
its start token. The
[demo](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/documentation/report_generation_demo.py)
decodes greedily with repetition penalty 1.2 and at most 128 new tokens, and keeps
the text before the first "###". Its stopping criterion names token 48134, which
lies outside RadLLaMA's 32,000-token vocabulary and never fires. The checkpoint's
image backbone differs from the released image-text checkpoint's.

Differences in the port:

- **Batch size one:** each scan is decoded alone, as upstream does.
- **Shared image keys and values:** computed once per scan and reused by all 13
  organ systems, because attention is causal and the image tokens come first.
- **Stopping:** a section stops at the end token, at the first "###" or after
  128 tokens. Upstream discards everything after the first "###", so stopping
  there changes no text. On the scans below every section reached "###" before
  the end token.
- **Special tokens:** upstream's CheXagentTokenizer ignores
  `skip_special_tokens` and would keep a trailing `</s>`. The port omits them.

Conversion with `--tokenizer` writes `image.safetensors` (the FP32 backbone and
adapter), four decoder shards with LoRA merged into the query and value weights in
FP32 as peft's `merge` does (`W + (B @ A) * alpha / r`), and the given
`tokenizer.json`. The shipped decoder is FP16 except its final norm and output
projection, which stay FP32; `--dtype float32` keeps the whole decoder FP32. The
`tokenizer.json` is RadLLaMA's `tokenizer.model` converted by transformers'
`LlamaTokenizerFast` with `legacy=False`. All 13 prompts tokenize to the same IDs
as the slow tokenizer, and decoding agrees.

`tests/test_report.py` runs upstream `generate` unchanged with a narrow four-layer
decoder at upstream's LoRA rank, a one-block-per-stage backbone and nonzero LoRA
updates, through conversion, the runner and a cohort. For real CT, the pinned
upstream model with the released checkpoint generated all 13 sections in FP32 on
NVIDIA GB10 (Torch 2.9.1+cu130, TF32 disabled) for 21 abdominal CTs: contrast CTs
`HCC_002`, `HCC_008`, `HCC_016`, `HCC_023`, `HCC_032`, `HCC_039`, `HCC_045`,
`HCC_052`, `HCC_058`, `HCC_063`, `HCC_064`, `HCC_073`, `HCC_079`, `HCC_085` and
`HCC_092` from HCC-TACE-Seg, the venous phase of CPTAC-CCRCC `C3L-01458`,
`C3N-00380`, `C3N-00435`, `C3N-01524` and `C3N-01536`, and AMOS `amos_0008`. Both
models read the same tensors from `merlin_mlx.prepare`. The comparison fed the
reference tokens back to measure the scores at every step that determines a
section's text. The FP32 decoder matched upstream on every section, so the
half-precision decoders were scored against it.

| Decoder | Identical sections | Max score difference | Peak MLX memory |
| :--- | ---: | ---: | ---: |
| FP32 | 273 of 273, token for token | 2.9 × 10⁻⁴ | 29.7 GB |
| FP16, FP32 output projection (shipped) | 272 of 273 | 0.49 | 16.0 GB |
| FP16 throughout | 271 of 273 | 0.49 | 15.8 GB |
| BF16, FP32 output projection | 259 of 273 | 3.5 | 16.0 GB |
| BF16 throughout | 247 of 273 | 3.5 | 15.8 GB |

Greedy decoding keeps the highest score, so precision decides near-ties. FP16 and
BF16 both store two bytes per weight; FP16 keeps 11 significant bits and BF16 keeps
8. FP32 scores from the final norm and output projection add 0.26 GB. The largest
value entering any decoder layer was about 2,130 on every scan, against FP16's
limit of 65,504. The FP16 decoder wrote "gastrointestinal tract: no evidence of
bowel obstruction." for the `HCC_016` bowel section, where upstream wrote "bowel:
normal." and its two highest-scoring first tokens differed by 0.16.

`run()` encodes the CT and frees the image backbone before it loads the decoder, and
`load_model()` keeps an unpacked backbone beside the decoder. On `HCC_063` (M5 Max,
MLX 0.32.5) the FP16 peaks were 14.3 GB for `run()` and 15.2 GB with `load_model()`,
against 15.2 and 15.7 GB with a resident backbone, packed for `load_model()`. All 13
sections were unchanged.

`quantize="8bit"` rounds each decoder layer's projection weights to 8-bit affine
integers in groups of 64 with `mx.quantize` while the bundle loads, one layer at a
time; the embedding, norms and FP32 output projection keep their precision. On
`HCC_063`, 12 of 13 sections matched the FP16 decoder token for token, and the
musculoskeletal section read "bones: no suspicious osseous lesions identified."
Peak MLX memory was 8.4 GB for `run()` and 9.2 GB with `load_model()`. Uncalibrated
4-bit weights turned all 13 sections into German or unrelated text and are not
offered.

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
