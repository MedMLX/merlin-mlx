<div align="center">

# Merlin

Extract a 2,048-value feature vector, four spatial feature grids and 1,692 phenotype probabilities from a 3D CT scan, draft its findings, score it against report text, or predict the five-year onset of six chronic diseases.

[![PyPI](https://img.shields.io/pypi/v/merlin-mlx)](https://pypi.org/project/merlin-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/merlin-mlx)](https://pypi.org/project/merlin-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/merlin-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/merlin-mlx/blob/main/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/merlin)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/merlin-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/merlin-mlx/main/docs/showcase.png" alt="Coronal CT projection beside two first-stage Merlin feature maps in orange and cyan" width="100%"></a>

<sub>Coronal maximum projections of a CT (left) and Merlin feature channels 89 and 47 (center and right). [TotalSegmentator](https://doi.org/10.5281/zenodo.10047263) case s1366, Jakob Wasserthal, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

[Model guide](https://medmlx.org/models/merlin-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/merlin) · [Original model](https://github.com/StanfordMIMI/Merlin)

</div>

| Input | Output |
| :--- | :--- |
| 3D CT in NIfTI with CT and HU metadata, or a prepared NumPy tensor | `merlin`: a 2,048-value vector per scan, four optional spatial feature grids and a probability for each of 1,692 phenotypes. `merlin-five-year`: the probability that each of six chronic diseases is diagnosed within five years. `merlin-report`: a findings section for each of 13 organ systems. |
| Report text, findings or prompts, with optional `merlin` features | `merlin-text`: a 512-value embedding per text and, given features, the cosine similarity of each scan and text |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `merlin` | 484 MB | 1.9 GB | One 224×224×160 CT per case with a shared encoder on an M5 Max |
| `merlin-five-year` | 470 MB | 1.9 GB | One 224×224×160 CT per case with a shared encoder on an M5 Max |
| `merlin-text` | 514 MB | 0.7 GB | Eight reports and prompts of up to 1,024 tokens scored against one CT on an M5 Max |
| `merlin-report` | 14.2 GB | 15.2 GB | All 13 sections for one 224×224×160 CT with `load_model()` on an M5 Max |

A single scan with the `merlin` or `merlin-five-year` `run()` peaked at 1.5 GB, and with the `merlin-report` `run()` at 14.3 GB.

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "merlin-mlx>=0.2.2"
```

## Run

For a CT documented in Hounsfield units (HU) and millimeters, save `{"Modality":"CT","IntensityUnits":"HU","SpatialUnits":"mm"}` in `ct.json` alongside `ct.nii.gz`.

```python
import numpy as np
from merlin_mlx import run

result = run(input_path="ct.nii.gz", metadata_path="ct.json", output_dir="features")
with np.load(result["outputs"]["features"]) as features:
    vector = features["pooled"][0, 0]
    print(vector.shape)  # (2048,)
print(result["details"]["top_phenotypes"][0][0])  # most probable phenotype
```

The [image encoder weights](https://huggingface.co/MedMLX/merlin) download on first use. Merlin prepares the scan in memory.

### Inputs and outputs

| Argument | Use |
| :--- | :--- |
| `input_path` | One scalar 3D `.nii` or `.nii.gz` file, or a prepared float32 `.npy` tensor shaped `(B, 1, H, W, D)` with values from 0 to 1. The unreleased development version refuses other values, such as raw HU. |
| `metadata_path` | Required for NIfTI only. Supply a JSON file with `Modality` set to `CT` and `IntensityUnits` set to `HU`. Include `SpatialUnits` set to `mm` if the header omits units. |
| `output_dir` | Directory for `features.npz`, `phenotypes.csv` and `features.json`, outside the weights directory |
| `output_selection` | `"all"` saves the vector and four grids. `"pooled"` saves only the vector. Both save the phenotypes. |
| `weights_path` | Optional local folder containing `model.safetensors`, `classifier.safetensors` and `config.json` |
| `overwrite` | Set to `True` to replace existing outputs. Defaults to `False`. |

| File | Contents |
| :--- | :--- |
| `features.npz` | Float32 `pooled` of shape `(1, B, 2048)`, plus `stage.0` through `stage.3` in `(B, D, H, W, C)` order when requested |
| `phenotypes.csv` | All 1,692 phenotypes for each scan, most probable first, with `batch`, `phecode`, `phenotype` and `probability` columns |
| `features.json` | Shapes, layouts, the five most probable phenotypes, checkpoint revision when available and, for NIfTI, source geometry and preparation transforms |

- **Units** — Confirm CT and HU from acquisition records or dataset documentation. The loader applies the NIfTI slope and intercept.
- **Phenotypes** — Merlin's classifier scores each [PheWAS phecode](https://github.com/StanfordMIMI/Merlin/blob/e1552df771367aa2589ec7dcfd3151dc91f8ce74/documentation/phenotypes.csv) from the pooled vector. Merlin learned them from diagnosis codes in the health record linked to each scan. Each probability is independent, so they do not sum to one.
- **Preparation** — Merlin reorients to RAS, resamples to 1.5×1.5×3 mm, maps −1,000 to 1,000 HU onto [0, 1] with clipping, then pads with zeros and center-crops to 224×224×160.
- **Return value** — `result["outputs"]` maps `features` to `features.npz`,
  `phenotypes` to `phenotypes.csv` and `metadata` to `features.json`. All three
  paths are absolute. `result["details"]` matches the JSON report.
- **Errors** — Invalid inputs, conflicting geometry and output collisions raise `InvalidInputError`. Missing or incompatible weights raise `AssetNotReadyError`.

### Cohorts

Use one encoder for sequential scans. Give each scan its own output directory. For a standard volume, `"pooled"` writes about 8 KB of features per case. The full archive takes 341 MB. Each `phenotypes.csv` takes about 90 KB.

```python
from merlin_mlx import load_model

with load_model() as model:
    for case in ("ct-a", "ct-b"):
        model.run(
            input_path=f"{case}.nii.gz",
            metadata_path=f"{case}.json",
            output_dir=f"features/{case}",
            output_selection="pooled",
        )
```

To save a prepared tensor for reuse, run `python -m merlin_mlx.prepare ct.nii.gz --metadata ct.json --output prepared.npy`. Pass `input_path="prepared.npy"` and omit `metadata_path`.

### Five-year disease risk

Stanford fine-tuned a separate copy of the encoder to predict whether a patient is diagnosed with each of six chronic diseases within five years of the scan. [Its weights](https://huggingface.co/MedMLX/merlin-five-year) download on first use.

```python
from merlin_mlx.five_year import run

result = run(input_path="ct.nii.gz", metadata_path="ct.json", output_dir="risk")
for item in result["details"]["predictions"][0]:
    print(item["disease"], item["probability"])
```

It takes the same `input_path`, `metadata_path`, `weights_path` and `overwrite` arguments. It writes `predictions.json` with the report fields of `features.json` and, for each scan, the probabilities of cardiovascular disease, ischemic heart disease, hypertension, diabetes mellitus, chronic kidney disease and osteoporosis. `merlin_mlx.five_year.load_model()` reuses one encoder across scans, like `load_model()`.

- **Intended patients** — Merlin learned each disease from patients without that diagnosis when the scan was acquired. A probability applies to a patient not yet diagnosed with that disease.

### Report text

Merlin learned to match each CT with its radiology report. `merlin-text` places text in the same 512-value space as the scan, so a report or a short finding can be compared with a CT. [Its weights](https://huggingface.co/MedMLX/merlin-text) download on first use.

```python
from merlin_mlx import run
from merlin_mlx.text import run as embed_text

scan = run(input_path="ct.nii.gz", metadata_path="ct.json", output_dir="features", output_selection="pooled")
result = embed_text(
    text=["cirrhosis", "normal liver", "ascites"],
    features_path=scan["outputs"]["features"],
    output_dir="text",
)
print(result["details"]["similarity"][0])  # one cosine similarity per text
```

`text` takes one string or a list. Merlin lowercases each text, splits it into words and punctuation as in training, and truncates it at 1,024 tokens. `text_embeddings.npz` holds the unit-length `text` embeddings and, with `features_path`, the scan's `image` embedding and the scan-by-text `similarity` matrix. `text.json` records token counts, truncation and the similarities. `merlin_mlx.text.load_model()` keeps the encoder loaded across calls.

- **Similarity** — Higher values mean closer agreement in Merlin's learned space. Compare the texts scored against one scan; a single value is not a probability.

### Report generation

`merlin-report` drafts the findings of an abdominal CT report. Merlin's image encoder turns the scan into image tokens, and RadLLaMA, a 7-billion-parameter radiology language model fine-tuned with Merlin, writes one section per organ system. [Its weights](https://huggingface.co/MedMLX/merlin-report) download on first use.

```python
from merlin_mlx.report import run as draft_report

result = draft_report(input_path="ct.nii.gz", metadata_path="ct.json", output_dir="report")
print(open(result["outputs"]["report"]).read())
```

`organ_systems` picks sections, in order, from lower thorax, liver, gallbladder, spleen, pancreas, adrenal glands, kidneys, bowel, peritoneum, pelvic, circulatory, lymph nodes and musculoskeletal; all 13 by default. `report.txt` holds one line per section. `report.json` adds each section's token count and why it stopped. Decoding follows Stanford's demo: greedy, with repetition penalty 1.2 and at most 128 new tokens per section. Pass `quantize="8bit"` to store the decoder layers as 8-bit integers: peak MLX memory falls to about 9 GB, and a section can be worded differently. `merlin_mlx.report.load_model()` keeps the generator loaded across calls.

- **Draft text** — Sections follow the style of Merlin's lowercase training reports, including image references such as "(3/90)" that do not point into your scan.

### Limits

- The image encoder returns the unnormalized mean of its final grid.
- The four grids have no patient-space mapping. Their values describe learned features.
- NIfTI files need finite intensities and a coded, nonsingular affine without shear. Coded qform and sform must agree. DICOM folders and masks are unsupported.

See the [technical notes](https://github.com/MedMLX/merlin-mlx/blob/main/docs/technical.md) for spatial shapes, the tensor API and comparisons with the [original Merlin model](https://doi.org/10.1038/s41586-026-10181-8).

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `merlin`, `merlin-five-year`, `merlin-text` and `merlin-report` from an MCP client.

For the CLI and MCP server, install the `vision` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[vision,mcp]>=0.17.0"
medmlx doctor merlin
medmlx describe merlin
```

Run these commands from the folder with your scan and metadata.

```sh
medmlx run merlin input_path=ct.nii.gz metadata_path=ct.json output_dir=outputs/cli-features
medmlx run merlin-five-year input_path=ct.nii.gz metadata_path=ct.json output_dir=outputs/cli-risk
medmlx run merlin-text 'text:=["cirrhosis","normal liver"]' features_path=outputs/cli-features/features.npz output_dir=outputs/cli-text
medmlx run merlin-report input_path=ct.nii.gz metadata_path=ct.json output_dir=outputs/cli-report
```

With `medmlx` and `merlin-mlx` installed in the same Python environment, [start a supervised cohort](https://github.com/MedMLX/medmlx/blob/v0.17.0/docs/workflows.md#run-a-cohort) for per-case results and errors.

```python
import medmlx

cases = [
    dict(input_path=f"{case}.nii.gz", metadata_path=f"{case}.json",
         output_dir=f"features/{case}", output_selection="pooled")
    for case in ("ct-a", "ct-b")
]
with medmlx.start_cohort("merlin", preparation={}, cases=cases) as cohort:
    for result in cohort.wait().cases:
        print(result.index, result.outputs if result.ok else result.error)
```

From an MCP client, run a single scan by passing the same arguments to `run_model`, then track it with `get_job`.

## License

[Apache-2.0](https://github.com/MedMLX/merlin-mlx/blob/main/LICENSE) for new code. Stanford’s encoders and weights retain their [MIT license](https://github.com/MedMLX/merlin-mlx/blob/main/UPSTREAM_LICENSE). The `merlin-report` decoder derives from Llama 2 and follows the [Llama 2 Community License](https://ai.meta.com/llama/license/). See [third-party notices](https://github.com/MedMLX/merlin-mlx/blob/main/THIRD_PARTY_NOTICES.md).
