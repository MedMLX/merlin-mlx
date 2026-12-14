<div align="center">

# Merlin

Extract a 2,048-value feature vector and four spatial feature grids from a 3D CT scan.

[![PyPI](https://img.shields.io/pypi/v/merlin-mlx)](https://pypi.org/project/merlin-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/merlin-mlx)](https://pypi.org/project/merlin-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/merlin-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/merlin-mlx/blob/main/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/merlin)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/merlin-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/merlin-mlx/main/docs/showcase.png" alt="Coronal CT projection beside two first-stage Merlin feature maps in orange and cyan" width="100%"></a>

<sub>Coronal maximum projections of a CT (left) and Merlin feature channels 89 and 47 (center and right). [TotalSegmentator](https://doi.org/10.5281/zenodo.10047263) case s1366, Jakob Wasserthal, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

[Model guide](https://medmlx.org/models/merlin-mlx/) · [Weights](https://huggingface.co/MedMLX/merlin) · [Original model](https://github.com/StanfordMIMI/Merlin)

</div>

| Input | Output |
| :--- | :--- |
| 3D CT in NIfTI with CT and HU metadata, or a prepared NumPy tensor | A 2,048-value vector per scan and four optional spatial feature grids |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `merlin` | 470 MB | 1.9 GB | One 224×224×160 CT per case with a shared encoder on an M5 Max |

A single scan with `run()` peaked at 1.5 GB.

## Install

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "merlin-mlx>=0.1.0"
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
```

The [image encoder weights](https://huggingface.co/MedMLX/merlin) download on first use. Merlin prepares the scan in memory.

### Inputs and outputs

| Argument | Use |
| :--- | :--- |
| `input_path` | One scalar 3D `.nii` or `.nii.gz` file, or a finite float32 `.npy` tensor shaped `(B, 1, H, W, D)` |
| `metadata_path` | Required for NIfTI only. Supply a JSON file with `Modality` set to `CT` and `IntensityUnits` set to `HU`. Include `SpatialUnits` set to `mm` if the header omits units. |
| `output_dir` | Directory for `features.npz` and `features.json`, outside the weights directory |
| `output_selection` | `"all"` saves the vector and four grids. `"pooled"` saves only the vector. |
| `weights_path` | Optional local folder containing `model.safetensors` and `config.json` |
| `overwrite` | Set to `True` to replace existing outputs. Defaults to `False`. |

| File | Contents |
| :--- | :--- |
| `features.npz` | Float32 `pooled` of shape `(1, B, 2048)`, plus `stage.0` through `stage.3` in `(B, D, H, W, C)` order when requested |
| `features.json` | Shapes, layouts, checkpoint revision when available and, for NIfTI, source geometry and preparation transforms |

- **Units** — Confirm CT and HU from acquisition records or dataset documentation. The loader applies the NIfTI slope and intercept.
- **Preparation** — Merlin reorients to RAS, resamples to 1.5×1.5×3 mm, maps −1,000 to 1,000 HU onto [0, 1] with clipping, then pads with zeros and center-crops to 224×224×160.
- **Return value** — `result["outputs"]` holds absolute file paths. `result["details"]` matches the JSON report.
- **Errors** — Invalid inputs, conflicting geometry and output collisions raise `InvalidInputError`. Missing or incompatible weights raise `AssetNotReadyError`.

### Cohorts

Use one encoder for sequential scans. Give each scan its own output directory. For a standard volume, `"pooled"` writes about 8 KB of features per case. The full archive takes 341 MB.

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

### Limits

- The image encoder returns the unnormalized mean of its final grid. It provides no text encoder, report generator or diagnostic predictions.
- The four grids have no patient-space mapping. Their values describe learned features.
- NIfTI files need finite intensities and a coded, nonsingular affine without shear. Coded qform and sform must agree. DICOM folders and masks are unsupported.

See the [technical notes](https://github.com/MedMLX/merlin-mlx/blob/main/docs/technical.md) for spatial shapes, the tensor API and comparisons with the [original Merlin model](https://doi.org/10.1038/s41586-026-10181-8).

## Use with MedMLX

Use the [MedMLX MCP server](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `merlin` from an MCP client.

```sh
uv tool install --python 3.13 --with "merlin-mlx>=0.1.0" "medmlx[mcp]>=0.13.1"
MEDMLX="$(uv tool dir --bin --color never)/medmlx"
mkdir -p "$HOME/medmlx-work"
claude mcp add --scope user medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"
```

For Codex, use `codex mcp add medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"`. Other MCP clients take the same command and arguments. From the folder with your scan and metadata, the same install provides the CLI.

```sh
medmlx describe merlin
medmlx run merlin input_path=ct.nii.gz metadata_path=ct.json output_dir=features
```

With `medmlx` and `merlin-mlx` installed in the same Python environment, [start a supervised cohort](https://github.com/MedMLX/medmlx#readme) for per-case results and errors.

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

> **For AI agents** — Prefer the MedMLX MCP tools (`list_models`, `describe_model`, `model_readiness`, `run_model`, `get_job`) for individual scans.

## License

[Apache-2.0](https://github.com/MedMLX/merlin-mlx/blob/main/LICENSE) for new code. Stanford’s image encoder and weights retain their [MIT license](https://github.com/MedMLX/merlin-mlx/blob/main/UPSTREAM_LICENSE). See [third-party notices](https://github.com/MedMLX/merlin-mlx/blob/main/THIRD_PARTY_NOTICES.md).
