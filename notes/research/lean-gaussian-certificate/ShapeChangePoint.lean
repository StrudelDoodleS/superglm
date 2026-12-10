import Mathlib

/-!
# A rule's stretch end that the fit finds

Two facts behind `sg.change_point()`, stated over the real numbers
(`notes/research/2026-12-09-change-point-search.md`).

1. A level stretch that ends at a found position is held by rows: a row and its opposite,
   each at least zero, for every slope coefficient on the stretch. `opposite_rows_iff` says the
   two sets of rows hold exactly `E b = 0`, and `opposite_rows_hold_level` that a curve whose
   slope on the stretch is a combination of those coefficients is level there.
2. A curve that falls up to a point and rises after it, and has a slope there, has slope zero
   at it: `slope_zero_at_turn`. `curvature_zero_at_bend` is the same fact about the slope of a
   curve that is convex up to the point and concave after it.

Not stated here: that the rows the package builds are the slope coefficients of its splines,
that they are sufficient for a rule on a stretch, and anything about floating-point arithmetic.
-/

namespace SuperGLM.ShapeChangePoint

open Set Matrix

variable {ι κ : Type*} [Fintype κ]

/-- A row and its opposite, each at least zero, hold that row at zero. -/
theorem opposite_rows_iff (E : Matrix ι κ ℝ) (b : κ → ℝ) :
    (0 ≤ E *ᵥ b ∧ 0 ≤ (-E) *ᵥ b) ↔ E *ᵥ b = 0 := by
  rw [neg_mulVec, neg_nonneg]
  exact ⟨fun h => le_antisymm h.2 h.1, fun h => by simp [h]⟩

/-- Opposite rows on a stretch's slope coefficients make the curve level on the stretch. -/
theorem opposite_rows_hold_level [Fintype ι] (E : Matrix ι κ ℝ) (b : κ → ℝ) (N : ι → ℝ → ℝ) (f : ℝ → ℝ)
    {lo hi : ℝ} (rows : 0 ≤ E *ᵥ b ∧ 0 ≤ (-E) *ᵥ b) (cont : ContinuousOn f (Icc lo hi))
    (slope : ∀ x ∈ Ico lo hi, HasDerivWithinAt f (∑ i, (E *ᵥ b) i * N i x) (Ici x) x) :
    ∀ x ∈ Icc lo hi, f x = f lo := by
  have zero := (opposite_rows_iff E b).1 rows
  exact constant_of_has_deriv_right_zero cont fun x hx => by simpa [zero] using slope x hx

/-- A curve that falls up to `c` and rises after it has slope zero at `c`, if it has one. -/
theorem slope_zero_at_turn {f : ℝ → ℝ} {lo c hi m : ℝ} (left : lo < c) (right : c < hi)
    (falls : AntitoneOn f (Icc lo c)) (rises : MonotoneOn f (Icc c hi))
    (slope : HasDerivAt f m c) : m = 0 := by
  have least : IsLocalMin f c := by
    filter_upwards [Icc_mem_nhds left right] with x hx
    rcases le_total x c with h | h
    · exact falls ⟨hx.1, h⟩ ⟨left.le, le_rfl⟩ h
    · exact rises ⟨le_rfl, right.le⟩ ⟨h, hx.2⟩ h
  exact least.hasDerivAt_eq_zero slope

/-- A slope `g` that rises up to `c` and falls after it, a bend from convex to concave, has
derivative zero at `c`, if it has one. -/
theorem curvature_zero_at_bend {g : ℝ → ℝ} {lo c hi m : ℝ} (left : lo < c) (right : c < hi)
    (convex : MonotoneOn g (Icc lo c)) (concave : AntitoneOn g (Icc c hi))
    (curvature : HasDerivAt g m c) : m = 0 := by
  simpa using slope_zero_at_turn left right convex.neg concave.neg curvature.neg

end SuperGLM.ShapeChangePoint

#print axioms SuperGLM.ShapeChangePoint.opposite_rows_iff
#print axioms SuperGLM.ShapeChangePoint.opposite_rows_hold_level
#print axioms SuperGLM.ShapeChangePoint.slope_zero_at_turn
#print axioms SuperGLM.ShapeChangePoint.curvature_zero_at_bend
