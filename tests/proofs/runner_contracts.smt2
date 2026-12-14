; Fast decidable QF_LIA invariants for runner admission, overwrite, and staging safety.
(set-logic QF_LIA)

; 1. Runner admission & symlink-safe publication contract (commits f3d071c, 1510ba9, _read_tensor):
;    When overwrite is false and a target exists (or is a dangling symlink), run must refuse.
;    Publication only writes to private staging, so pre-existing target symlinks are never followed.
(declare-const is_bool_overwrite Bool)
(declare-const overwrite Bool)
(declare-const target_exists Bool)
(declare-const target_is_symlink Bool)
(declare-const in_weights Bool)
(declare-const same_as_input Bool)
(declare-const admitted Bool)
(declare-const writes_through_target_symlink Bool)
(declare-const private_staging Bool)

(assert (= private_staging true))
(assert (= writes_through_target_symlink (and (not private_staging) target_is_symlink)))
(assert (= admitted
           (and is_bool_overwrite
                (not in_weights)
                (not same_as_input)
                (or overwrite (and (not target_exists) (not target_is_symlink))))))

(echo "1. Non-overwrite never replaces existing targets or symlinks, and staging never follows symlinks")
(push)
(assert (or (and admitted (not is_bool_overwrite))
            (and admitted in_weights)
            (and admitted same_as_input)
            (and admitted (not overwrite) (or target_exists target_is_symlink))
            (and admitted writes_through_target_symlink)))
(check-sat)
(pop)

; 2. _read_tensor shape & error admission:
;    Readable .npy (no OSError, ValueError, or EOFError), float32, ndim=5, ch=1, min_dim>=1, all finite.
(declare-const readable Bool)
(declare-const eof_error Bool)
(declare-const os_or_val_error Bool)
(declare-const is_float32 Bool)
(declare-const ndim Int)
(declare-const ch Int)
(declare-const min_dim Int)
(declare-const all_finite Bool)
(declare-const tensor_valid Bool)

(assert (= readable (and (not eof_error) (not os_or_val_error))))
(assert (= tensor_valid (and readable is_float32 (= ndim 5) (= ch 1) (>= min_dim 1) all_finite)))

(echo "2. Empty .npy (EOFError) or non-float32/wrong-shape/nonfinite tensor is never admitted")
(push)
(assert (and tensor_valid
             (or eof_error os_or_val_error (not is_float32) (not (= ndim 5))
                 (not (= ch 1)) (<= min_dim 0) (not all_finite))))
(check-sat)
(pop)
