; Fast decidable QF_LIA invariants for CT preparation pad/crop geometry (merlin_mlx/prepare.py).
(set-logic QF_LIA)

; 1. Symmetric zero-pad + center spatial crop always yields exact target width t
;    with valid bounds 0 <= start <= end <= padded, for any m >= 1 and t >= 1.
(declare-const m Int)
(declare-const t Int)
(declare-const w Int)
(declare-const pad_before Int)
(declare-const pad_after Int)
(declare-const padded Int)
(declare-const raw_start Int)
(declare-const start Int)
(declare-const end Int)

(assert (>= m 1))
(assert (>= t 1))
(assert (= w (ite (> t m) (- t m) 0)))
(assert (= pad_before (div w 2)))
(assert (= pad_after (- w pad_before)))
(assert (= padded (+ m pad_before pad_after)))
(assert (= raw_start (- (div padded 2) (div t 2))))
(assert (= start (ite (> raw_start 0) raw_start 0)))
(assert (= end (+ start t)))

(echo "1. Pad+crop output bounds and exact target size")
(push)
(assert (or (< padded t)
            (< start 0)
            (> end padded)
            (not (= (- end start) t))))
(check-sat)
(pop)

; 2. When m < t, pad reaches exact target t and crop is a no-op (start=0, end=t).
(echo "2. Small volume (m < t) pads to t with no crop")
(push)
(assert (< m t))
(assert (or (not (= padded t))
            (not (= start 0))
            (not (= end t))))
(check-sat)
(pop)

; 3. When m >= t, padding is zero and crop preserves exact centered window.
(echo "3. Large volume (m >= t) adds zero padding")
(push)
(assert (>= m t))
(assert (or (not (= pad_before 0))
            (not (= pad_after 0))
            (not (= padded m))))
(check-sat)
(pop)

; 4. Canonical Merlin SHAPE (224, 224, 160) affine origin translation sign:
;    net_shift = start - pad_before <= 0 when m < t, >= 0 when m >= t.
(declare-const net_shift Int)
(assert (= net_shift (- start pad_before)))
(echo "4. Net affine origin shift matches pad/crop regime")
(push)
(assert (or (and (< m t) (> net_shift 0))
            (and (>= m t) (< net_shift 0))))
(check-sat)
(pop)
