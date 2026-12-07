; Negative control: candidate zeroing predicated RORV must be distinguishable from an unpredicated (no zeroing) reference.
; Expect sat: a counterexample exists where some predicate lane is inactive and the unpredicated reference is nonzero.

(declare-const p0 (_ BitVec 32))
(declare-const p1 (_ BitVec 32))
(declare-const p2 (_ BitVec 32))
(declare-const p3 (_ BitVec 32))
(declare-const x0 (_ BitVec 32))
(declare-const x1 (_ BitVec 32))
(declare-const x2 (_ BitVec 32))
(declare-const x3 (_ BitVec 32))
(declare-const k0 (_ BitVec 32))
(declare-const k1 (_ BitVec 32))
(declare-const k2 (_ BitVec 32))
(declare-const k3 (_ BitVec 32))

(define-fun sve1_ror_ref ((x (_ BitVec 32)) (k (_ BitVec 32))) (_ BitVec 32)
  (let ((km (bvand k (_ bv31 32))))
    (bvor (bvlshr x km)
          (bvshl x (bvand (bvsub (_ bv32 32) km) (_ bv31 32))))))

(assert
  (or
    (distinct (axis_instr_rorv__l0 p0 x0 k0) (sve1_ror_ref x0 k0))
    (distinct (axis_instr_rorv__l1 p1 x1 k1) (sve1_ror_ref x1 k1))
    (distinct (axis_instr_rorv__l2 p2 x2 k2) (sve1_ror_ref x2 k2))
    (distinct (axis_instr_rorv__l3 p3 x3 k3) (sve1_ror_ref x3 k3))
  ))
(check-sat)
