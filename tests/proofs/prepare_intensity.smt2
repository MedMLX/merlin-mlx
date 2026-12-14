; Fast decidable QF_LRA invariants for HU intensity scaling and post-scaling zero pad.
(set-logic QF_LRA)

(declare-const x1 Real)
(declare-const x2 Real)
(declare-const raw1 Real)
(declare-const raw2 Real)
(declare-const y1 Real)
(declare-const y2 Real)

; ScaleIntensityRanged(a_min=-1000, a_max=1000, b_min=0, b_max=1, clip=True)
(assert (= raw1 (/ (+ x1 1000.0) 2000.0)))
(assert (= raw2 (/ (+ x2 1000.0) 2000.0)))
(assert (= y1 (ite (< raw1 0.0) 0.0 (ite (> raw1 1.0) 1.0 raw1))))
(assert (= y2 (ite (< raw2 0.0) 0.0 (ite (> raw2 1.0) 1.0 raw2))))

; 1. Output always lies in [0, 1].
(echo "1. Clipped HU scaling stays in [0, 1]")
(push)
(assert (or (< y1 0.0) (> y1 1.0)))
(check-sat)
(pop)

; 2. Values <= -1000 HU map to 0.0 (matching post-scaling zero padding), >= 1000 HU map to 1.0.
(echo "2. Endpoint clamping matches -1000 HU zero-pad equivalence")
(push)
(assert (or (and (<= x1 (- 1000.0)) (not (= y1 0.0)))
            (and (>= x1 1000.0) (not (= y1 1.0)))))
(check-sat)
(pop)

; 3. Monotonicity: x1 <= x2 => y1 <= y2.
(echo "3. HU scaling is monotone non-decreasing")
(push)
(assert (<= x1 x2))
(assert (> y1 y2))
(check-sat)
(pop)
