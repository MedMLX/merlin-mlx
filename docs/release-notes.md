# Release notes

## 0.3.0

Merlin now rejects prepared tensors that still contain raw Hounsfield units. Supply a preprocessed tensor or pass a NIfTI scan with its CT metadata. The package now supports MLX 0.33.

### Highlights

- **Less memory for long reports.** `merlin-text` peaks at 0.64 GB instead of 1.21 GB for eight texts that include two long reports, measured on an M5 Max. The embeddings are identical.

### Upgrade notes

- **Update PyTorch before converting checkpoints.** The `convert` extra now installs PyTorch 2.14.1. Version 2.9.1 can run code hidden in an untrusted checkpoint (CVE-2026-24747).

## 0.2.2

Adds 8-bit report generation, which cuts peak memory from 15.2 GB to 8.4 GB on an abdominal CT.

### Highlights
- **Reports in 8.4 GB.** Pass `quantize="8bit"` to `merlin-report`. A section can be worded differently from the default.
- **Lower default peak.** One-shot reports peak at 14.3 GB instead of 15.2 GB with unchanged text.
- **Python 3.14 support.** Installs on Python 3.13 and 3.14.

### Fixes
- **Problems reported before loading.** Invalid CT metadata and text inputs are caught before the models load.

## 0.2.1

Merlin now stops when it cannot read a complete CT batch or produce valid scores.

### Fixes

- **Prevent silently skipped scans.** Merlin used to read only the first array in a file with several appended arrays. Save the scans in a single `.npy` array with shape `(B, 1, H, W, D)`.
- **Protect scans and model weights.** CT preparation refuses to overwrite the source scan or its metadata. Saving results also checks whether an output would replace a linked model file.
- **Keep the requested filename.** Preparing a scan as `scan.NPY` no longer creates `scan.NPY.npy`.
- **Catch damaged inputs early.** Merlin flags duplicate metadata fields and missing or repeated pooled features in an archive.
- **Check weights before inference.** Merlin rejects incompatible tokenizers and malformed model weights before they can distort scores or text.
- **Flag numerical errors.** Merlin reports an error if it cannot normalize an embedding or if report generation overflows. Previously, a report could appear complete with an empty section.
- **Write consistent feature archives.** NumPy versions before 2.2 could add an extra array named `allow_pickle` to the output. Merlin now writes only the requested arrays.
- **Limit cached GPU memory.** Standalone runs now honor the same MLX cache limit as MedMLX. Set `MEDMLX_MLX_CACHE_LIMIT_MB` to choose a limit in MiB.

### Upgrade notes

- **More MLX versions work.** Merlin accepts any MLX 0.32 release from [0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) onward.
