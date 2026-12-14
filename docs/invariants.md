# Merlin MLX Formal Invariants

This document records the formal SMT2 proof obligations in `tests/proofs/` and the
property-based test coverage in `tests/test_properties.py`.

## Proof obligations

All SMT2 scripts stay in decidable quantifier-free fragments (`QF_LIA`, `QF_LRA`)
and execute via `z3 -T:15 -smt2` through `tests/proofs/test_proofs.py`.

| Proof file | Fragment | Obligations | Covered module |
| --- | --- | --- | --- |
| `tests/proofs/prepare_geometry.smt2` | `QF_LIA` | Symmetric zero-pad + center-crop exact output size, valid slice bounds (`0 <= start <= end <= padded`), no-crop on small inputs (`m < t`), zero-pad on large inputs (`m >= t`), and net affine origin shift sign. | `merlin_mlx.prepare` |
| `tests/proofs/prepare_intensity.smt2` | `QF_LRA` | Clipped HU scaling bounds `[0, 1]`, endpoint clamping (`<= -1000 -> 0`, `>= 1000 -> 1` matching post-scaling zero-padding), and monotonicity. | `merlin_mlx.prepare` |
| `tests/proofs/encoder_shapes.smt2` | `QF_LIA` | Positive stem output dimensions covering `(H, W)`, 32-channel alignment across all four `I3ResNet152` stages (zero NAX channel padding), 775-tensor bundle inventory for depths `(3, 8, 36, 3)`, and factored 2-variable stride indexing bounds/injectivity. | `merlin_mlx._stem`, `merlin_mlx.bundle`, `merlin_mlx.encoder` |
| `tests/proofs/runner_contracts.smt2` | `QF_LIA` | Admission rules for `overwrite` (bool-only, symlink/existing target refusal), private staging symlink safety, and `_read_tensor` refusal on `EOFError`, non-float32, bad shape, or nonfinite inputs. | `merlin_mlx.medmlx` |

## Property-based checks

`tests/test_properties.py` exercises randomized inputs with Hypothesis:

- **CT preparation**: arbitrary positive 3D shapes padded/cropped to target sizes match MONAI `SpatialPadd` + `CenterSpatialCropd` in both voxel values and `prepared_affine`; orthogonal axis permutations/flips preserve prepared HU tensors; invalid metadata/geometry contracts are refused.
- **Stem & encoder**: `stem_convolution` matches a channel-major FP32 reference across arbitrary `(B, D, H, W)` shapes and accepts both raw `(64, 3, 7, 7, 3)` and pre-transposed `(3, 3, 7, 7, 64)` weights; `Profile` and `expected_shapes` invariants hold across positive 4-stage depths; `ImageEncoder.encode` rejects nonfinite inputs and bad interventions while returning finite `(1, B, 2048)` and 4 spatial grids.
- **Runner & staging (`_read_tensor`)**: non-bool `overwrite`, wrong tensor shapes/dtypes, nonfinite values, and empty/truncated `.npy` files (`EOFError`) all raise `InvalidInputError`; `publish` staging in `run()` and `prepare()` replaces pre-existing symlinks on `overwrite=True` without modifying symlink targets, and refuses pre-existing symlinks on `overwrite=False`.
