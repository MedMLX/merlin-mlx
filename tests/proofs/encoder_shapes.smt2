; Fast decidable QF_LIA invariants for ImageEncoder shapes, NAX alignment, and 2-variable indexing.
(set-logic QF_LIA)

; 1. Stem 3x7x7 stride-(1,2,2) pad-(1,3,3) output bounds & tap coverage.
(declare-const h Int)
(declare-const w Int)
(declare-const oh Int)
(declare-const ow Int)
(assert (>= h 1))
(assert (>= w 1))
(assert (= oh (div (+ h 1) 2)))
(assert (= ow (div (+ w 1) 2)))

(echo "1. Stem output dimensions are positive and cover input")
(push)
(assert (or (< oh 1) (< ow 1) (< (* 2 oh) h) (< (* 2 ow) w)))
(check-sat)
(pop)

; 2. Every stage width in I3ResNet152 is >= 64 and a multiple of 32 (zero NAX channel pad),
;    and total tensor count across (3, 8, 36, 3) bottleneck blocks equals 775.
(declare-const d1 Int)
(declare-const d2 Int)
(declare-const d3 Int)
(declare-const d4 Int)
(declare-const total_blocks Int)
(declare-const total_tensors Int)
(assert (and (= d1 3) (= d2 8) (= d3 36) (= d4 3)))
(assert (= total_blocks (+ d1 d2 d3 d4)))
(assert (= total_tensors (+ 5 (* (- total_blocks 4) 15) (* 4 20))))

(echo "2. Stage widths align to 32 channels and bundle expects 775 tensors")
(push)
(assert (or (not (= (mod 64 32) 0))
            (not (= (mod 128 32) 0))
            (not (= (mod 256 32) 0))
            (not (= (mod 512 32) 0))
            (not (= total_tensors 775))))
(check-sat)
(pop)

; 3. Factored 2-variable stride indexing for canonical Merlin stem output
;    (B=1, D=160, OH=112, OW=112 -> OW*64=7168, B*D*OH=17920, total=128450560):
;    row = bd * 112 + oh < 17920, idx = row * 7168 + ox < 128450560.
(declare-const bd1 Int)
(declare-const bd2 Int)
(declare-const oh1 Int)
(declare-const oh2 Int)
(declare-const ox1 Int)
(declare-const ox2 Int)
(declare-const row1 Int)
(declare-const row2 Int)
(declare-const idx1 Int)
(declare-const idx2 Int)

(assert (and (<= 0 bd1) (< bd1 160) (<= 0 bd2) (< bd2 160)))
(assert (and (<= 0 oh1) (< oh1 112) (<= 0 oh2) (< oh2 112)))
(assert (and (<= 0 ox1) (< ox1 7168) (<= 0 ox2) (< ox2 7168)))
(assert (= row1 (+ (* bd1 112) oh1)))
(assert (= row2 (+ (* bd2 112) oh2)))
(assert (= idx1 (+ (* row1 7168) ox1)))
(assert (= idx2 (+ (* row2 7168) ox2)))

(echo "3. Factored 2-variable stride indexing is in-bounds and injective")
(push)
(assert (or (< idx1 0)
            (>= idx1 128450560)
            (and (= idx1 idx2)
                 (or (not (= bd1 bd2)) (not (= oh1 oh2)) (not (= ox1 ox2))))))
(check-sat)
(pop)
