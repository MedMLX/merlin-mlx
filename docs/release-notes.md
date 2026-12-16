# Release notes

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
