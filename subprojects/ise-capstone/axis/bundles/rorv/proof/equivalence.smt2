; Positive equivalence obligation: candidate zeroing predicated RORV == masked SVE1 shift-OR reference for all four 32-bit lanes, arbitrary data/counts/predicate bits.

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

(define-fun pred_active ((p (_ BitVec 32))) Bool
  (distinct (bvand p (_ bv1 32)) (_ bv0 32)))

(assert
  (or
    (distinct (axis_instr_rorv__l0 p0 x0 k0) (ite (pred_active p0) (sve1_ror_ref x0 k0) (_ bv0 32)))
    (distinct (axis_instr_rorv__l1 p1 x1 k1) (ite (pred_active p1) (sve1_ror_ref x1 k1) (_ bv0 32)))
    (distinct (axis_instr_rorv__l2 p2 x2 k2) (ite (pred_active p2) (sve1_ror_ref x2 k2) (_ bv0 32)))
    (distinct (axis_instr_rorv__l3 p3 x3 k3) (ite (pred_active p3) (sve1_ror_ref x3 k3) (_ bv0 32)))
  ))
(check-sat)
