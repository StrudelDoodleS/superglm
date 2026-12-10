import Mathlib

/-!
# Rules on an interaction

`sg.interaction(a, b, constraint=...)` holds a rule on the table an interaction's two inputs
make. The fit imposes it by linear rows on coefficients. These statements are the real-number
facts behind those rows, as `src/superglm/features/_interaction_rules.py` builds them.

Setting. The interaction's table at `(x, z)`, on the linear predictor, is
`∑ i j, φ i (x) * ψ j (z) * Θ i j`: each input reads the table's net `Θ` through weights that
are non-negative and sum to one (a clamped B-spline basis, the indicators of a factor's
levels, the two ends of a numeric input's range).

Cited, not proved here: that a clamped B-spline basis is non-negative, sums to one, and has
tail sums that rise (they are its I-splines; Wu and Zhang, *Ann. Statist.* 40(3), 2012,
equation 4.2). The rows are sufficient along a spline, and not necessary there; along levels
they are the rule (`gap_widens_iff_adjacent`). Nothing here concerns floating-point
evaluation, the solver, or whether the code builds these rows.
-/

open Finset

namespace SuperGLM.InteractionRules

/-- Whatever does not depend on both inputs cancels in a mixed difference: the mixed difference
of the linear predictor is the interaction's own. -/
theorem mixed_difference_of_total (f g : ℝ → ℝ) (t : ℝ → ℝ → ℝ) (r x x' z z' : ℝ) :
    ((f x' + g z' + t x' z' + r) - (f x + g z' + t x z' + r))
      - ((f x' + g z + t x' z + r) - (f x + g z + t x z + r))
      = (t x' z' - t x z') - (t x' z - t x z) := by ring

/-- One input. `d` is the change of its weights from `x` to a larger `x'`: it sums to zero and
every tail of it is non-negative (a B-spline basis' tail sums rise: they are its I-splines).
Coefficients that rise then give a value that rises. -/
theorem rises_of_coefficients {n : ℕ} (a d : ℕ → ℝ)
    (ha : ∀ j, j + 1 < n → a j ≤ a (j + 1))
    (ht : ∀ k, 0 ≤ ∑ j ∈ Ico k n, d j) (h0 : ∑ j ∈ range n, d j = 0) :
    0 ≤ ∑ j ∈ range n, d j * a j := by
  have key : ∀ i m, m + i + 1 = n →
      a m * ∑ j ∈ Ico m n, d j ≤ ∑ j ∈ Ico m n, d j * a j := by
    intro i
    induction i with
    | zero =>
      intro m hm
      have : n = m + 1 := by omega
      subst this
      simp [mul_comm]
    | succ i ih =>
      intro m hm
      have hlt : m < n := by omega
      have h1 := ih (m + 1) (by omega)
      have hstep := ha m (by omega)
      have htail := ht (m + 1)
      rw [Finset.sum_eq_sum_Ico_succ_bot hlt, Finset.sum_eq_sum_Ico_succ_bot hlt]
      nlinarith [mul_nonneg (sub_nonneg.mpr hstep) htail]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp
  · have h := key (n - 1) 0 (by omega)
    rw [← Finset.range_eq_Ico] at h
    rw [h0, mul_zero] at h
    exact h

/-- **The differences rules.** Every mixed second difference of the net is non-negative, so the
gap between two values of one input never falls as the other rises, anywhere on the rectangle.
`d` and `e` are the changes of the two inputs' weights. Nothing is asked of a derivative. -/
theorem gap_widens_of_net {m n : ℕ} (Θ : ℕ → ℕ → ℝ) (d e : ℕ → ℝ)
    (hrows : ∀ i j, i + 1 < m → j + 1 < n →
      0 ≤ (Θ (i + 1) (j + 1) - Θ i (j + 1)) - (Θ (i + 1) j - Θ i j))
    (hd : ∀ k, 0 ≤ ∑ i ∈ Ico k m, d i) (hd0 : ∑ i ∈ range m, d i = 0)
    (he : ∀ k, 0 ≤ ∑ j ∈ Ico k n, e j) (he0 : ∑ j ∈ range n, e j = 0) :
    0 ≤ ∑ j ∈ range n, e j * ∑ i ∈ range m, d i * Θ i j := by
  refine rises_of_coefficients (fun j => ∑ i ∈ range m, d i * Θ i j) e ?_ he he0
  intro j hj
  have h := rises_of_coefficients (n := m) (fun i => Θ i (j + 1) - Θ i j) d
    (fun i hi => by have := hrows i j hi hj; linarith) hd hd0
  have hs : ∑ i ∈ range m, d i * (Θ i (j + 1) - Θ i j)
      = ∑ i ∈ range m, d i * Θ i (j + 1) - ∑ i ∈ range m, d i * Θ i j := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- On levels the rows are the rule: adjacent mixed differences are non-negative exactly when
all of them are. -/
theorem gap_widens_iff_adjacent {m n : ℕ} (Θ : ℕ → ℕ → ℝ) :
    (∀ i j, i + 1 < m → j + 1 < n →
      0 ≤ (Θ (i + 1) (j + 1) - Θ i (j + 1)) - (Θ (i + 1) j - Θ i j)) ↔
    (∀ i i' j j', i ≤ i' → i' < m → j ≤ j' → j' < n →
      0 ≤ (Θ i' j' - Θ i j') - (Θ i' j - Θ i j)) := by
  constructor
  · intro h i i' j j' hi hi' hj hj'
    have inner : ∀ k, k + 1 < n → ∀ i', i ≤ i' → i' < m →
        0 ≤ (Θ i' (k + 1) - Θ i (k + 1)) - (Θ i' k - Θ i k) := by
      intro k hk i' hi
      induction i', hi using Nat.le_induction with
      | base => intro _; simp
      | succ p hp ih =>
        intro hlt
        have := ih (by omega)
        have := h p k hlt hk
        linarith
    induction j', hj using Nat.le_induction with
    | base => simp
    | succ q hq ih =>
      have := ih (by omega)
      have := inner q hj' i' hi hi'
      linarith
  · intro h i j hi hj
    exact h i (i + 1) j (j + 1) (by omega) hi (by omega) hj

/-- **The cap.** Every entry of the net lies in `[lo, hi]`, so the table does everywhere. -/
theorem capped_of_net {α β : Type*} [Fintype α] [Fintype β] (φ : α → ℝ) (ψ : β → ℝ)
    (Θ : α → β → ℝ) (lo hi : ℝ) (hφ : ∀ i, 0 ≤ φ i) (hψ : ∀ j, 0 ≤ ψ j)
    (hφ1 : ∑ i, φ i = 1) (hψ1 : ∑ j, ψ j = 1) (hΘ : ∀ i j, lo ≤ Θ i j ∧ Θ i j ≤ hi) :
    lo ≤ ∑ i, ∑ j, φ i * ψ j * Θ i j ∧ ∑ i, ∑ j, φ i * ψ j * Θ i j ≤ hi := by
  have hone : ∀ c : ℝ, ∑ i, ∑ j, φ i * ψ j * c = c := by
    intro c
    have h1 : ∀ i, ∑ j, φ i * ψ j * c = φ i * c := by
      intro i
      rw [← Finset.sum_mul, ← Finset.mul_sum, hψ1, mul_one]
    simp only [h1]
    rw [← Finset.sum_mul, hφ1, one_mul]
  constructor
  · calc lo = ∑ i, ∑ j, φ i * ψ j * lo := (hone lo).symm
      _ ≤ _ := Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (hΘ i j).1 (mul_nonneg (hφ i) (hψ j))
  · calc ∑ i, ∑ j, φ i * ψ j * Θ i j ≤ ∑ i, ∑ j, φ i * ψ j * hi :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (hΘ i j).2 (mul_nonneg (hφ i) (hψ j))
      _ = hi := hone hi

/-- **The step limit.** Between two adjacent levels of an ordered input the table moves by
`∑ j, ψ j (z) * s j`, with `s j` the step of the net's column `j`. Bounded for each column, it
is bounded at every `z`. -/
theorem step_of_net {β : Type*} [Fintype β] (ψ s : β → ℝ) (lo hi : ℝ)
    (hψ : ∀ j, 0 ≤ ψ j) (hψ1 : ∑ j, ψ j = 1) (hs : ∀ j, lo ≤ s j ∧ s j ≤ hi) :
    lo ≤ ∑ j, ψ j * s j ∧ ∑ j, ψ j * s j ≤ hi := by
  have h := capped_of_net (α := Unit) (fun _ => 1) ψ (fun _ j => s j) lo hi (fun _ => zero_le_one)
    hψ (by simp) hψ1 (fun _ j => hs j)
  simpa using h

/-- **Why a floor of 1.0 is refused on a table that averages 1.0.** On the log scale: values
that average to zero under positive weights and never fall below zero are all zero. -/
theorem floor_at_average_is_flat {α : Type*} [Fintype α] (μ f : α → ℝ) (hμ : ∀ i, 0 < μ i)
    (hmean : ∑ i, μ i * f i = 0) (hf : ∀ i, 0 ≤ f i) : ∀ i, f i = 0 := by
  intro i
  have h := (Finset.sum_eq_zero_iff_of_nonneg
    (fun j _ => mul_nonneg (hμ j).le (hf j))).mp hmean i (Finset.mem_univ i)
  rcases mul_eq_zero.mp h with h | h
  · exact absurd h (hμ i).ne'
  · exact h

/-- **Why a differences rule is refused on a stretch with two ends.** The gap only rises and is
zero at both ends, so it is zero between them. -/
theorem flat_between_two_ends {g : ℝ → ℝ} {a b : ℝ} (hg : MonotoneOn g (Set.Icc a b))
    (ha : g a = 0) (hb : g b = 0) : ∀ x ∈ Set.Icc a b, g x = 0 := by
  intro x hx
  have hab : a ≤ b := hx.1.trans hx.2
  have h1 := hg (Set.left_mem_Icc.mpr hab) hx hx.1
  have h2 := hg hx (Set.right_mem_Icc.mpr hab) hx.2
  linarith

/-- **Counterexample: rows at the knots are not enough.** Three weights that sum to one, one of
them negative (a cardinal `cr` basis between its knots): every entry is capped at 1 and the
value is above it. -/
theorem rows_at_knots_not_sufficient :
    ∃ φ θ : Fin 3 → ℝ, ∑ i, φ i = 1 ∧ (∀ i, θ i ≤ 1) ∧ 1 < ∑ i, φ i * θ i := by
  refine ⟨![3 / 5, 3 / 5, -1 / 5], ![1, 1, 0], ?_, ?_, ?_⟩
  · norm_num [Fin.sum_univ_three]
  · intro i; fin_cases i <;> norm_num
  · norm_num [Fin.sum_univ_three]

end SuperGLM.InteractionRules

#print axioms SuperGLM.InteractionRules.mixed_difference_of_total
#print axioms SuperGLM.InteractionRules.rises_of_coefficients
#print axioms SuperGLM.InteractionRules.gap_widens_of_net
#print axioms SuperGLM.InteractionRules.gap_widens_iff_adjacent
#print axioms SuperGLM.InteractionRules.capped_of_net
#print axioms SuperGLM.InteractionRules.step_of_net
#print axioms SuperGLM.InteractionRules.floor_at_average_is_flat
#print axioms SuperGLM.InteractionRules.flat_between_two_ends
#print axioms SuperGLM.InteractionRules.rows_at_knots_not_sufficient
