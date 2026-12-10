import Mathlib

/-!
# A limit on a curve's slope

`C.max_step(up, down, per=)` on a spline holds the slope of the log curve between
`log(1 - down) / per` and `log(1 + up) / per` by linear rows on the derivative's B-spline
coefficients; on ordered levels it holds each step between neighbours between those numbers
times the distance between the two levels. These statements are the real-number facts that
take the rows to what a user is promised: over any distance `d`, in the direction of rising
input, the relativity changes by a factor between `(1 - down) ^ (d / per)` and
`(1 + up) ^ (d / per)`.

The slope is the **right** derivative, which a continuous piecewise polynomial has at every
point of `[a, b)`. So a straight spline's corners, a flat stretch's ends and the point where a
held level's curve stops moving are covered without being named.

Cited, not proved here: that the derivative of a B-spline curve is the B-spline curve, one
degree lower, on the coefficients the rows state, and that B-splines are non-negative and sum
to one (de Boor, *A Practical Guide to Splines*, ch. IX and X). That the rows reach a term's
interactions is `joint_slice_row` in `ShapeReach.lean`, whose bound need not be zero. Nothing
here concerns floating-point evaluation, the solver, or whether the code builds these rows.
-/

open Set
open scoped BigOperators

namespace SuperGLM

/-- **The rows bound the slope.** A weighted average of numbers inside `[least, most]` is
inside it. Only the coefficients with weight at the point need a row: the ones a stretch or a
knot span leaves out weigh nothing there. -/
theorem slope_of_rows {ι : Type*} [Fintype ι] (w d : ι → ℝ) (least most : ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i, w i = 1)
    (hd : ∀ i, w i ≠ 0 → least ≤ d i ∧ d i ≤ most) :
    least ≤ ∑ i, w i * d i ∧ ∑ i, w i * d i ≤ most := by
  have low : ∀ i, w i * least ≤ w i * d i := fun i => by
    by_cases h : w i = 0
    · simp [h]
    · exact mul_le_mul_of_nonneg_left (hd i h).1 (hw i)
  have high : ∀ i, w i * d i ≤ w i * most := fun i => by
    by_cases h : w i = 0
    · simp [h]
    · exact mul_le_mul_of_nonneg_left (hd i h).2 (hw i)
  constructor
  · calc least = ∑ i, w i * least := by rw [← Finset.sum_mul, hsum, one_mul]
      _ ≤ ∑ i, w i * d i := Finset.sum_le_sum fun i _ => low i
  · calc ∑ i, w i * d i ≤ ∑ i, w i * most := Finset.sum_le_sum fun i _ => high i
      _ = most := by rw [← Finset.sum_mul, hsum, one_mul]

/-- A continuous curve whose right slope is at most `most` rises by at most `most` times the
distance. -/
theorem rise_le_of_right_slope_le {f f' : ℝ → ℝ} {x y most : ℝ} (hxy : x ≤ y)
    (hf : ContinuousOn f (Icc x y))
    (hf' : ∀ t ∈ Ico x y, HasDerivWithinAt f (f' t) (Ici t) t)
    (hs : ∀ t ∈ Ico x y, f' t ≤ most) :
    f y - f x ≤ most * (y - x) := by
  have line : ∀ t : ℝ, HasDerivAt (fun t => f x + most * (t - x)) most t := fun t => by
    simpa using (((hasDerivAt_id t).sub_const x).const_mul most).const_add (f x)
  have h := image_le_of_deriv_right_le_deriv_boundary (f := f) (f' := f') hf hf'
    (B := fun t => f x + most * (t - x)) (B' := fun _ => most) (by simp)
    (fun t _ => (line t).continuousAt.continuousWithinAt)
    (fun t _ => (line t).hasDerivWithinAt) hs (right_mem_Icc.mpr hxy)
  have h' : f y ≤ f x + most * (y - x) := h
  linarith

/-- **A bounded slope bounds the change over any distance, both ways.** -/
theorem change_of_slope {f f' : ℝ → ℝ} {a b least most : ℝ}
    (hf : ContinuousOn f (Icc a b))
    (hf' : ∀ t ∈ Ico a b, HasDerivWithinAt f (f' t) (Ici t) t)
    (hs : ∀ t ∈ Ico a b, least ≤ f' t ∧ f' t ≤ most)
    {x y : ℝ} (hx : a ≤ x) (hxy : x ≤ y) (hy : y ≤ b) :
    least * (y - x) ≤ f y - f x ∧ f y - f x ≤ most * (y - x) := by
  have inside : ∀ t ∈ Ico x y, t ∈ Ico a b := fun t ht =>
    ⟨hx.trans ht.1, ht.2.trans_le hy⟩
  have cont : ContinuousOn f (Icc x y) := hf.mono (Icc_subset_Icc hx hy)
  constructor
  · have h := rise_le_of_right_slope_le (f := fun t => -f t) (f' := fun t => -f' t)
      (most := -least) hxy cont.neg
      (fun t ht => (hf' t (inside t ht)).neg)
      (fun t ht => neg_le_neg (hs t (inside t ht)).1)
    have h' : -f y - -f x ≤ -least * (y - x) := h
    linarith
  · exact rise_le_of_right_slope_le hxy cont (fun t ht => hf' t (inside t ht))
      (fun t ht => (hs t (inside t ht)).2)

/-- **Neighbours chain to any two levels**, each step at its own distance. -/
theorem change_of_steps (e v : ℕ → ℝ) (least most : ℝ) {i j : ℕ} (hij : i ≤ j)
    (h : ∀ k, i ≤ k → k < j → least * (v (k + 1) - v k) ≤ e (k + 1) - e k ∧
      e (k + 1) - e k ≤ most * (v (k + 1) - v k)) :
    least * (v j - v i) ≤ e j - e i ∧ e j - e i ≤ most * (v j - v i) := by
  induction j, hij using Nat.le_induction with
  | base => simp
  | succ n hn ih =>
    have before := ih fun k hk hkn => h k hk (hkn.trans n.lt_succ_self)
    have step := h n hn n.lt_succ_self
    constructor <;> nlinarith [before.1, before.2, step.1, step.2]

/-- **What the user reads.** A log change inside the limit times the distance is a factor
between `(1 - down) ^ (d / per)` and `(1 + up) ^ (d / per)`. -/
theorem factor_of_change {change d up down per : ℝ} (hup : 0 < 1 + up) (hdown : 0 < 1 - down)
    (h : Real.log (1 - down) / per * d ≤ change ∧ change ≤ Real.log (1 + up) / per * d) :
    (1 - down) ^ (d / per) ≤ Real.exp change ∧ Real.exp change ≤ (1 + up) ^ (d / per) := by
  rw [Real.rpow_def_of_pos hup, Real.rpow_def_of_pos hdown]
  constructor
  · refine Real.exp_le_exp.mpr (le_trans (le_of_eq ?_) h.1)
    ring
  · refine Real.exp_le_exp.mpr (h.2.trans (le_of_eq ?_))
    ring

/-- **The slope limit, end to end.** A continuous curve whose right slope on `[a, b)` stays
between `log(1 - down) / per` and `log(1 + up) / per`: from `x` to a later `y` in `[a, b]` its
relativity changes by a factor inside the limit to the power of their distance over `per`. -/
theorem slope_limit {f f' : ℝ → ℝ} {a b up down per : ℝ} (hup : 0 < 1 + up)
    (hdown : 0 < 1 - down) (hf : ContinuousOn f (Icc a b))
    (hf' : ∀ t ∈ Ico a b, HasDerivWithinAt f (f' t) (Ici t) t)
    (hs : ∀ t ∈ Ico a b, Real.log (1 - down) / per ≤ f' t ∧ f' t ≤ Real.log (1 + up) / per)
    {x y : ℝ} (hx : a ≤ x) (hxy : x ≤ y) (hy : y ≤ b) :
    (1 - down) ^ ((y - x) / per) ≤ Real.exp (f y - f x) ∧
      Real.exp (f y - f x) ≤ (1 + up) ^ ((y - x) / per) :=
  factor_of_change hup hdown (change_of_slope hf hf' hs hx hxy hy)

/-- The same between two ordered levels, `v` their values. -/
theorem level_limit (e v : ℕ → ℝ) {up down per : ℝ} (hup : 0 < 1 + up) (hdown : 0 < 1 - down)
    {i j : ℕ} (hij : i ≤ j)
    (h : ∀ k, i ≤ k → k < j → Real.log (1 - down) / per * (v (k + 1) - v k) ≤ e (k + 1) - e k ∧
      e (k + 1) - e k ≤ Real.log (1 + up) / per * (v (k + 1) - v k)) :
    (1 - down) ^ ((v j - v i) / per) ≤ Real.exp (e j - e i) ∧
      Real.exp (e j - e i) ≤ (1 + up) ^ ((v j - v i) / per) :=
  factor_of_change hup hdown (change_of_steps e v _ _ hij h)

end SuperGLM
