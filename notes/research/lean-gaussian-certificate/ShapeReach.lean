import Mathlib

/-!
# Shape rules that reach a term's interactions

`C.increasing.with_interactions` (and the same word on the other rule words) holds a term's
rule on the term together with every interaction that contains it. The fit imposes it by
linear rows on coefficients. These statements are the real-number facts behind those rows,
as `src/superglm/features/_reach.py` builds them.

Setting. A term has raw coefficients `c : ι → ℝ`, and a rule row is a pair `(a, b)` read as
`b ≤ a ⬝ᵥ c`. Hold every other input fixed and move the term: the fitted surface traces a
slice, the term's own basis on the coefficients

    c + ∑ k, ∑ v, w k v • Γ k v

where `k` runs over the distinct partners, `v` over partner `k`'s corners, `Γ k v` is the
corner vector (linear in the interactions' coefficients) and `w k v` is the weight the
partner's value gives that corner: its own basis function there, or the indicator of its
level.

What is proved: a row that holds at every combination of corners holds on every slice;
where each combination is attained it is also necessary; the forms the construction uses
(corners by partner, the absent corner, the tensor and the slope per level, a held curve).
Each claim that fails without a further hypothesis has its counterexample here.

What is not proved here and is cited in the note instead: that a B-spline basis is
non-negative and sums to one on its base interval, that its functions are linearly
independent there, and the step from rows on a coefficient vector to the shape of the curve
(the existing theory of a term's own rule). Nothing here concerns floating-point evaluation,
the solver, or whether the code builds these rows correctly.

Note: `notes/research/2026-12-09-shape-rules-reaching-interactions.md`.
Repository audit base: ed837b5b8 (branch `feat/rules-reach-interactions`).
Date: 2026-12-09.
-/

open Matrix
open scoped BigOperators

namespace SuperGLM

/-! ## 1. Rows at the corners are sufficient -/

section Sufficiency

variable {ι K : Type*} [Fintype ι] [Fintype K] {V : K → Type*} [∀ k, Fintype (V k)]

/-- **The core.** What a rule row reads on a slice is its reading `t` on the term plus, for
each partner `k`, the weighted average of its readings `g k v` at that partner's corners. If
`b ≤ t + ∑ k, g k (σ k)` at every combination `σ` of corners, the row holds for every choice
of weights that are non-negative and sum to one over each partner's corners.

The readings are arbitrary numbers, so a corner whose curve is read at a held value (a
separated level, `_SplineRows.slice_rows`) is covered: its reading is the row built on the
curve as it is scored. -/
theorem slice_reading_of_corner_readings
    (g w : (k : K) → V k → ℝ) (t b : ℝ)
    (hw : ∀ k v, 0 ≤ w k v) (hsum : ∀ k, ∑ v, w k v = 1)
    (hrows : ∀ σ : (k : K) → V k, b ≤ t + ∑ k, g k (σ k)) :
    b ≤ t + ∑ k, ∑ v, w k v * g k v := by
  have hne : ∀ k, Nonempty (V k) := by
    intro k
    by_contra hk
    rw [not_nonempty_iff] at hk
    have h := hsum k
    simp at h
  have hmin : ∀ k, ∃ m : V k, ∀ v, g k m ≤ g k v := fun k =>
    haveI := hne k
    Finite.exists_min (g k)
  choose m hm using hmin
  have hk : ∀ k, g k (m k) ≤ ∑ v, w k v * g k v := by
    intro k
    calc g k (m k) = ∑ v, w k v * g k (m k) := by rw [← Finset.sum_mul, hsum k, one_mul]
      _ ≤ ∑ v, w k v * g k v :=
          Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_left (hm k v) (hw k v)
  have hall : ∑ k, g k (m k) ≤ ∑ k, ∑ v, w k v * g k v :=
    Finset.sum_le_sum fun k _ => hk k
  linarith [hrows m]

/-- The rows at every combination of corners say the same as one slack per partner: numbers
`s k` below every reading of partner `k`, with `b ≤ t + ∑ k, s k`. Rows then add across
partners instead of multiplying, at the price of the extra variables. The fit does not use
this form; it is the one to use where the product of corners is too large. -/
theorem corner_rows_iff_slack [∀ k, Nonempty (V k)] (g : (k : K) → V k → ℝ) (t b : ℝ) :
    (∀ σ : (k : K) → V k, b ≤ t + ∑ k, g k (σ k)) ↔
      ∃ s : K → ℝ, (∀ k v, s k ≤ g k v) ∧ b ≤ t + ∑ k, s k := by
  constructor
  · intro h
    have hmin : ∀ k, ∃ m : V k, ∀ v, g k m ≤ g k v := fun k => Finite.exists_min (g k)
    choose m hm using hmin
    exact ⟨fun k => g k (m k), fun k v => hm k v, h m⟩
  · rintro ⟨s, hs, hb⟩ σ
    have hall : ∑ k, s k ≤ ∑ k, g k (σ k) := Finset.sum_le_sum fun k _ => hs k (σ k)
    linarith

/-- **Sufficiency, in coefficients.** A rule row `(a, b)` that holds at `c + ∑ k, Γ k (σ k)`
for every combination `σ` of the partners' corners holds at the coefficients of every slice.
The bound `b` need not be zero: a cap's rows are covered because the weights sum to one. -/
theorem joint_slice_row
    (a c : ι → ℝ) (b : ℝ) (Γ : (k : K) → V k → ι → ℝ) (w : (k : K) → V k → ℝ)
    (hw : ∀ k v, 0 ≤ w k v) (hsum : ∀ k, ∑ v, w k v = 1)
    (hrows : ∀ σ : (k : K) → V k, b ≤ a ⬝ᵥ (c + ∑ k, Γ k (σ k))) :
    b ≤ a ⬝ᵥ (c + ∑ k, ∑ v, w k v • Γ k v) := by
  have h := slice_reading_of_corner_readings (fun k v => a ⬝ᵥ Γ k v) w (a ⬝ᵥ c) b hw hsum
    (fun σ => by simpa [dotProduct_add, dotProduct_sum] using hrows σ)
  simpa [dotProduct_add, dotProduct_sum] using h

end Sufficiency

/-- **Counterexample: rows on one interaction at a time are not sufficient.** The term rises
by `1` and two interactions each take `3/4` back. The term alone and the term with either
interaction rise; the three together fall. So the rows are stated on the total, at
combinations of corners.

The same numbers are why a term crossed with itself is refused: moving it moves both
margins at once, and each margin's rows hold the other one fixed. -/
theorem rows_one_interaction_at_a_time_not_sufficient :
    ∃ t g₁ g₂ : ℝ, 0 ≤ t ∧ 0 ≤ t + g₁ ∧ 0 ≤ t + g₂ ∧ t + g₁ + g₂ < 0 :=
  ⟨1, -3 / 4, -3 / 4, by norm_num, by norm_num, by norm_num, by norm_num⟩

/-- **Counterexample: weights of either sign are not enough.** Weights `3/2` and `-1/2` sum
to one; both corners read at least zero and the slice reads `-1/2`. So a partner on a basis
whose functions go negative (the cardinal `cr`) is refused. -/
theorem weights_of_either_sign_not_sufficient :
    ∃ w g : Fin 2 → ℝ, ∑ v, w v = 1 ∧ (∀ v, 0 ≤ g v) ∧ ∑ v, w v * g v < 0 := by
  refine ⟨![3 / 2, -1 / 2], ![0, 1], by norm_num [Fin.sum_univ_two], fun v => ?_,
    by norm_num [Fin.sum_univ_two]⟩
  fin_cases v <;> norm_num

/-! ## 2. Where the rows are also necessary, and where they are not -/

section Necessity

variable {ι K : Type*} [Fintype ι] [Fintype K] {V : K → Type*} [∀ k, Fintype (V k)]
  [∀ k, DecidableEq (V k)]

/-- **Necessity at an attained combination.** `W z` are the weights of the joint input `z`.
If the row holds on the slice of every joint input, and some input `z₀` puts every partner
exactly at its corner `σ k` (levels do: their weights are indicators), then the row at the
combination `σ` holds. Only actual inputs are assumed, not every weight vector. -/
theorem corner_row_of_slice_rows {Z : Type*}
    (a c : ι → ℝ) (b : ℝ) (Γ : (k : K) → V k → ι → ℝ) (W : Z → (k : K) → V k → ℝ)
    (hslices : ∀ z, b ≤ a ⬝ᵥ (c + ∑ k, ∑ v, W z k v • Γ k v))
    (σ : (k : K) → V k) (z₀ : Z) (hz₀ : ∀ k v, W z₀ k v = if v = σ k then 1 else 0) :
    b ≤ a ⬝ᵥ (c + ∑ k, Γ k (σ k)) := by
  have hone : ∀ k, ∑ v, W z₀ k v • Γ k v = Γ k (σ k) := by
    intro k
    simp [hz₀]
  have h := hslices z₀
  simp only [hone] at h
  exact h

/-- **Exact across partners whose corners are attained** (levels; the two ends of a numeric
partner's range). When every combination of corners is the weight pattern of some joint
input, the rows at the combinations hold if and only if the row holds on every slice. So
they refuse no fit whose every slice meets the term's own rows. Those rows may themselves
be stricter than the rule they state (`padded_quadratic_row_not_necessary`). -/
theorem corner_rows_iff_slice_rows {Z : Type*}
    (a c : ι → ℝ) (b : ℝ) (Γ : (k : K) → V k → ι → ℝ) (W : Z → (k : K) → V k → ℝ)
    (hw : ∀ z k v, 0 ≤ W z k v) (hsum : ∀ z k, ∑ v, W z k v = 1)
    (hattained : ∀ σ : (k : K) → V k, ∃ z, ∀ k v, W z k v = if v = σ k then 1 else 0) :
    (∀ σ : (k : K) → V k, b ≤ a ⬝ᵥ (c + ∑ k, Γ k (σ k))) ↔
      ∀ z, b ≤ a ⬝ᵥ (c + ∑ k, ∑ v, W z k v • Γ k v) := by
  constructor
  · intro h z
    exact joint_slice_row a c b Γ (W z) (hw z) (hsum z) h
  · intro h σ
    obtain ⟨z₀, hz₀⟩ := hattained σ
    exact corner_row_of_slice_rows a c b Γ W h σ z₀ hz₀

end Necessity

/-- The quadratic B-spline basis of `[0, 1]` with no interior knot. -/
def quadraticBasis (z : ℝ) : Fin 3 → ℝ := ![(1 - z) ^ 2, 2 * z * (1 - z), z ^ 2]

/-- **Counterexample: an unattained corner's row is not necessary.** A partner on
`quadraticBasis`, non-negative and summing to one, whose corners read `1, -1/2, 1`. The
slice reads at least `1/4` at every partner value, and the middle corner, which no partner
value attains, reads less than zero. So across a spline partner the rows are on the safe
side, not exact. -/
theorem unattained_corner_row_not_necessary :
    (∀ z ∈ Set.Icc (0 : ℝ) 1, ∀ v, 0 ≤ quadraticBasis z v) ∧
    (∀ z, ∑ v, quadraticBasis z v = 1) ∧
    (∀ z, 1 / 4 ≤ ∑ v, quadraticBasis z v * (![1, -1 / 2, 1] : Fin 3 → ℝ) v) ∧
    (![1, -1 / 2, 1] : Fin 3 → ℝ) 1 < 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro z ⟨h0, h1⟩ v
    fin_cases v
    · exact sq_nonneg (1 - z)
    · exact mul_nonneg (mul_nonneg (by norm_num) h0) (sub_nonneg.mpr h1)
    · exact sq_nonneg z
  · intro z
    rw [Fin.sum_univ_three]
    show (1 - z) ^ 2 + 2 * z * (1 - z) + z ^ 2 = 1
    ring
  · intro z
    rw [Fin.sum_univ_three]
    show 1 / 4 ≤ (1 - z) ^ 2 * 1 + 2 * z * (1 - z) * (-1 / 2) + z ^ 2 * 1
    nlinarith [sq_nonneg (z - 1 / 2)]
  · show (-1 / 2 : ℝ) < 0
    norm_num

section Padded

variable (t₁ t₂ t₃ t₄ x : ℝ)

/-- The three quadratic B-splines active on the first span `[t₂, t₃]` of a base interval,
with `t₁` the knot before it and `t₄` the knot after it (the Cox-de Boor recursion). -/
noncomputable def firstSpan₀ : ℝ := (t₃ - x) ^ 2 / ((t₃ - t₁) * (t₃ - t₂))

/-- See `firstSpan₀`. -/
noncomputable def firstSpan₁ : ℝ :=
  (x - t₁) * (t₃ - x) / ((t₃ - t₁) * (t₃ - t₂)) + (t₄ - x) * (x - t₂) / ((t₄ - t₂) * (t₃ - t₂))

/-- See `firstSpan₀`. -/
noncomputable def firstSpan₂ : ℝ := (x - t₂) ^ 2 / ((t₄ - t₂) * (t₃ - t₂))

end Padded

/-- **Counterexample: a rising curve whose direction row fails.** The `ps` and `bs` bases
start their knots a little before the term's range, here at `t₂ < 0` for a range that starts
at zero. On the first span the curve `x ^ 2` has coefficients, rises from zero on, and every
set of coefficients that draws it there has its second below its first, against the first
row of an increasing rule. So on a padded quadratic basis that rule's rows are on the safe
side, along the term itself. -/
theorem padded_quadratic_row_not_necessary {t₁ t₂ t₃ t₄ : ℝ}
    (h12 : t₁ < t₂) (h2 : t₂ < 0) (h3 : 0 < t₃) (h34 : t₃ < t₄) :
    (∀ x ∈ Set.Icc 0 t₃, 0 ≤ firstSpan₀ t₁ t₂ t₃ x ∧ 0 ≤ firstSpan₁ t₁ t₂ t₃ t₄ x ∧
      0 ≤ firstSpan₂ t₂ t₃ t₄ x ∧
      firstSpan₀ t₁ t₂ t₃ x + firstSpan₁ t₁ t₂ t₃ t₄ x + firstSpan₂ t₂ t₃ t₄ x = 1) ∧
    StrictMonoOn (fun x : ℝ => x ^ 2) (Set.Icc 0 t₃) ∧
    (∃ c₀ c₁ c₂ : ℝ, ∀ x, c₀ * firstSpan₀ t₁ t₂ t₃ x + c₁ * firstSpan₁ t₁ t₂ t₃ t₄ x +
      c₂ * firstSpan₂ t₂ t₃ t₄ x = x ^ 2) ∧
    ∀ c₀ c₁ c₂ : ℝ, (∀ x ∈ Set.Icc 0 t₃, c₀ * firstSpan₀ t₁ t₂ t₃ x +
      c₁ * firstSpan₁ t₁ t₂ t₃ t₄ x + c₂ * firstSpan₂ t₂ t₃ t₄ x = x ^ 2) → c₁ < c₀ := by
  have h31 : 0 < t₃ - t₁ := by linarith
  have h32 : 0 < t₃ - t₂ := by linarith
  have h42 : 0 < t₄ - t₂ := by linarith
  have n31 : t₃ - t₁ ≠ 0 := h31.ne'
  have n32 : t₃ - t₂ ≠ 0 := h32.ne'
  have n42 : t₄ - t₂ ≠ 0 := h42.ne'
  refine ⟨?_, ?_, ⟨t₁ * t₂, t₂ * t₃, t₃ * t₄, ?_⟩, ?_⟩
  · rintro x ⟨hx0, hx3⟩
    have e1 : 0 ≤ x - t₁ := by linarith
    have e2 : 0 ≤ x - t₂ := by linarith
    have e3 : 0 ≤ t₃ - x := by linarith
    have e4 : 0 ≤ t₄ - x := by linarith
    refine ⟨?_, ?_, ?_, ?_⟩
    · unfold firstSpan₀; positivity
    · unfold firstSpan₁; positivity
    · unfold firstSpan₂; positivity
    · unfold firstSpan₀ firstSpan₁ firstSpan₂
      field_simp
      ring
  · rintro x ⟨hx0, -⟩ y - hxy
    show x ^ 2 < y ^ 2
    nlinarith
  · intro x
    unfold firstSpan₀ firstSpan₁ firstSpan₂
    field_simp
    ring
  · intro c₀ c₁ c₂ hc
    have e0 := hc 0 ⟨le_refl 0, h3.le⟩
    have em := hc (t₃ / 2) ⟨by linarith, by linarith⟩
    have e3 := hc t₃ ⟨h3.le, le_refl t₃⟩
    set u := (c₀ - c₁) / ((t₃ - t₁) * (t₃ - t₂)) with hu
    set v := (c₂ - c₁) / ((t₄ - t₂) * (t₃ - t₂)) with hv
    have key : ∀ x, c₀ * firstSpan₀ t₁ t₂ t₃ x + c₁ * firstSpan₁ t₁ t₂ t₃ t₄ x +
        c₂ * firstSpan₂ t₂ t₃ t₄ x = c₁ + u * (t₃ - x) ^ 2 + v * (x - t₂) ^ 2 := by
      intro x
      rw [hu, hv]
      unfold firstSpan₀ firstSpan₁ firstSpan₂
      field_simp
      ring
    rw [key] at e0 em e3
    have hsq : (u + v) * t₃ ^ 2 = 1 * t₃ ^ 2 := by linear_combination 2 * e3 + 2 * e0 - 4 * em
    have huv : u + v = 1 := mul_right_cancel₀ (pow_ne_zero 2 h3.ne') hsq
    have hslope : (u * t₃ + v * t₂) * t₃ = 0 * t₃ := by
      linear_combination (-2) * em + (1 / 2) * e3 + (3 / 2) * e0
    have hb : u * t₃ + v * t₂ = 0 := mul_right_cancel₀ h3.ne' hslope
    have hd : c₀ - c₁ = u * ((t₃ - t₁) * (t₃ - t₂)) := by
      rw [hu]
      field_simp
    have hd' : c₀ - c₁ = -t₂ * (t₃ - t₁) := by
      rw [hd]
      linear_combination (t₃ - t₁) * hb - (t₃ - t₁) * t₂ * huv
    have hpos : 0 < -t₂ * (t₃ - t₁) := mul_pos (neg_pos.mpr h2) h31
    linarith

/-! ## 3. The term's own row -/

section OwnRow

variable {ι K : Type*} [Fintype ι] [Fintype K] {V : K → Type*}

/-- **When the corner rows imply the term's own row.** If every partner has non-negative
weights summing to one that average its corner vectors to zero (a tensor's centred partner
margin gives them: the training mean of its basis), the rows at the combinations of corners
imply the row on the term alone. -/
theorem own_row_of_centred_corners [∀ k, Fintype (V k)]
    (a c : ι → ℝ) (b : ℝ) (Γ : (k : K) → V k → ι → ℝ) (ω : (k : K) → V k → ℝ)
    (hω : ∀ k v, 0 ≤ ω k v) (hsum : ∀ k, ∑ v, ω k v = 1)
    (hcentre : ∀ k, ∑ v, ω k v • Γ k v = 0)
    (hrows : ∀ σ : (k : K) → V k, b ≤ a ⬝ᵥ (c + ∑ k, Γ k (σ k))) :
    b ≤ a ⬝ᵥ c := by
  have h := joint_slice_row a c b Γ ω hω hsum hrows
  simpa [hcentre] using h

/-- **The combination with every interaction absent is the term's own row**, which is why
`_reach._attach` leaves that combination out: the own rows are kept and already state it. -/
theorem absent_combination_row_is_own_row
    (a c : ι → ℝ) (Γ : (k : K) → V k → ι → ℝ) (σ₀ : (k : K) → V k)
    (habsent : ∀ k, Γ k (σ₀ k) = 0) :
    a ⬝ᵥ (c + ∑ k, Γ k (σ₀ k)) = a ⬝ᵥ c := by
  simp [habsent]

/-- **Adding the reaching rows only restricts.** On one design, the fits that satisfy the
term's own rows and the reaching rows are among the fits that satisfy the own rows. `θ.1` is
the term's coefficients, `θ.2` the corner vectors, and `r` runs over the rule's rows. This
compares two sets of rows on one basis; a `cr` term's interactions change basis when the
word is added, so it says nothing about that fit against the one without the word. -/
theorem reaching_fits_subset_own_fits {R : Type*} (a : R → ι → ℝ) (b : R → ℝ) :
    {θ : (ι → ℝ) × ((k : K) → V k → ι → ℝ) |
        (∀ r, b r ≤ a r ⬝ᵥ θ.1) ∧
          ∀ r (σ : (k : K) → V k), b r ≤ a r ⬝ᵥ (θ.1 + ∑ k, θ.2 k (σ k))} ⊆
      {θ | ∀ r, b r ≤ a r ⬝ᵥ θ.1} :=
  fun _ h => h.1

end OwnRow

/-- **Counterexample: without a centring combination the own row is not implied.** A level
with log relativity `c + x β` against the base, `x` in `[1, 2]`: with `c = 1/2`, `β = -1/3`
and upper bound `1/5`, the rows at both ends of the range hold (`1/6` and `-1/6`) and the
level's own row fails (`1/2`). So the term's own rows must be kept beside the reaching rows,
as `_reach._attach` does. -/
theorem own_row_not_implied_by_end_rows :
    ∃ c β u : ℝ, c + 1 * β ≤ u ∧ c + 2 * β ≤ u ∧ ¬ c ≤ u :=
  ⟨1 / 2, -1 / 3, 1 / 5, by norm_num, by norm_num, by norm_num⟩

/-! ## 4. Corners by partner, not by interaction -/

section Partners

variable {ι P : Type*} [Fintype P] {I V : P → Type*} [∀ q, Fintype (I q)]

/-- Interactions `k : I q` read at one partner `q` share that partner's weights, so the
slice is in corner form with one corner vector per partner corner: the sum of the corner
vectors of the interactions read there. -/
theorem shared_partner_slice [∀ q, Fintype (V q)]
    (c : ι → ℝ) (Γ : (q : P) → I q → V q → ι → ℝ) (w : (q : P) → V q → ℝ) :
    c + ∑ q, ∑ k, ∑ v, w q v • Γ q k v = c + ∑ q, ∑ v, w q v • ∑ k, Γ q k v := by
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Finset.smul_sum]

/-- **Rows over combinations of partner corners are sufficient**, however many interactions
are read at each partner (`_reach._attach`: `partners`, `axes`, `grid`). -/
theorem slice_row_of_partner_rows [Fintype ι] [∀ q, Fintype (V q)]
    (a c : ι → ℝ) (b : ℝ) (Γ : (q : P) → I q → V q → ι → ℝ) (w : (q : P) → V q → ℝ)
    (hw : ∀ q v, 0 ≤ w q v) (hsum : ∀ q, ∑ v, w q v = 1)
    (hrows : ∀ σ : (q : P) → V q, b ≤ a ⬝ᵥ (c + ∑ q, ∑ k, Γ q k (σ q))) :
    b ≤ a ⬝ᵥ (c + ∑ q, ∑ k, ∑ v, w q v • Γ q k v) := by
  rw [shared_partner_slice]
  exact joint_slice_row a c b (fun q v => ∑ k, Γ q k v) w hw hsum hrows

/-- Rows that let every interaction pick its corner separately imply the rows by partner:
the rows by partner are the weaker set. So where two interactions with one partner column
are given separate corners (their level sets or knots differ), the rows are more than the
rule needs and still sufficient. -/
theorem partner_rows_of_interaction_rows [Fintype ι]
    (a c : ι → ℝ) (b : ℝ) (Γ : (q : P) → I q → V q → ι → ℝ)
    (hrows : ∀ τ : (q : P) → I q → V q, b ≤ a ⬝ᵥ (c + ∑ q, ∑ k, Γ q k (τ q k)))
    (σ : (q : P) → V q) :
    b ≤ a ⬝ᵥ (c + ∑ q, ∑ k, Γ q k (σ q)) :=
  hrows fun q _ => σ q

/-- **Exact by partner.** When every combination of partner corners is the weight pattern of
some joint input (each partner a factor), the rows by partner hold if and only if the row
holds on every slice, also when two interactions share a partner. -/
theorem partner_rows_iff_slice_rows [Fintype ι] [∀ q, Fintype (V q)]
    [∀ q, DecidableEq (V q)] {Z : Type*}
    (a c : ι → ℝ) (b : ℝ) (Γ : (q : P) → I q → V q → ι → ℝ) (W : Z → (q : P) → V q → ℝ)
    (hw : ∀ z q v, 0 ≤ W z q v) (hsum : ∀ z q, ∑ v, W z q v = 1)
    (hattained : ∀ σ : (q : P) → V q, ∃ z, ∀ q v, W z q v = if v = σ q then 1 else 0) :
    (∀ σ : (q : P) → V q, b ≤ a ⬝ᵥ (c + ∑ q, ∑ k, Γ q k (σ q))) ↔
      ∀ z, b ≤ a ⬝ᵥ (c + ∑ q, ∑ k, ∑ v, W z q v • Γ q k v) := by
  simp only [shared_partner_slice]
  exact corner_rows_iff_slice_rows a c b (fun q v => ∑ k, Γ q k v) W hw hsum hattained

end Partners

/-- **Counterexample: rows by interaction refuse a fit that keeps the rule.** Two
interactions with one factor partner (`false` its base level, `true` its other level) add
`+1` and `-1` to the term at the level and nothing at the base. Every slice has total
interaction zero, and both rows by partner hold. The combination that takes the base for the
first interaction and the level for the second, which no row of data can produce, reads `-1`. -/
theorem interaction_rows_refuse_a_valid_fit :
    ∃ Γ : Fin 2 → Bool → ℝ,
      (∀ k, Γ k false = 0) ∧
      (∀ w : Bool → ℝ, ∑ k, ∑ v, w v * Γ k v = 0) ∧
      (∀ v : Bool, 0 ≤ ∑ k, Γ k v) ∧
      ∃ τ : Fin 2 → Bool, ∑ k, Γ k (τ k) < 0 := by
  refine ⟨![fun v => if v then 1 else 0, fun v => if v then -1 else 0], ?_, ?_, ?_,
    ⟨![false, true], ?_⟩⟩
  · intro k
    fin_cases k <;> simp
  · intro w
    simp [Fin.sum_univ_two]
  · intro v
    cases v <;> simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]

/-! ## 5. A flat stretch -/

section Flat

variable {ι K : Type*} [Fintype ι] [Fintype K] {V : K → Type*} [∀ k, Fintype (V k)]

/-- **A flat stretch held at the term and at every corner holds on every slice**, whatever
the weights: no sign or sum condition is needed. `e` is one row of the flat rule, read
`e ⬝ᵥ c = 0`. -/
theorem flat_on_every_joint_slice
    (e c : ι → ℝ) (Γ : (k : K) → V k → ι → ℝ) (w : (k : K) → V k → ℝ)
    (hc : e ⬝ᵥ c = 0) (hΓ : ∀ k v, e ⬝ᵥ Γ k v = 0) :
    e ⬝ᵥ (c + ∑ k, ∑ v, w k v • Γ k v) = 0 := by
  simp [dotProduct_add, dotProduct_sum, hc, hΓ]

/-- **Flat at the corners is necessary where combinations are attained and a base exists.**
If the stretch is flat on the slice of every joint input, every combination of corners is
some input's weight pattern, and every partner has a corner with `Γ = 0` (a base level),
then every corner vector is flat there. `Γ k v` is the sum over the interactions read at
partner `k`. -/
theorem flat_corner_of_flat_slices_attained [DecidableEq K] [∀ k, DecidableEq (V k)]
    {Z : Type*}
    (e c : ι → ℝ) (Γ : (k : K) → V k → ι → ℝ) (W : Z → (k : K) → V k → ℝ)
    (hslices : ∀ z, e ⬝ᵥ (c + ∑ k, ∑ v, W z k v • Γ k v) = 0)
    (hattained : ∀ σ : (k : K) → V k, ∃ z, ∀ k v, W z k v = if v = σ k then 1 else 0)
    (base : (k : K) → V k) (hbase : ∀ k, Γ k (base k) = 0) :
    ∀ k v, e ⬝ᵥ Γ k v = 0 := by
  have hc : e ⬝ᵥ c = 0 := by
    obtain ⟨z, hz⟩ := hattained base
    simpa [hz, hbase] using hslices z
  intro k v
  obtain ⟨z, hz⟩ := hattained (Function.update base k v)
  have hone : ∀ j, ∑ u, W z j u • Γ j u = Γ j (Function.update base k v j) := by
    intro j
    simp [hz]
  have h := hslices z
  simp only [hone] at h
  rw [dotProduct_add, hc, zero_add, dotProduct_sum, Finset.sum_eq_single k] at h
  · simpa using h
  · intro j _ hj
    rw [Function.update_of_ne hj, hbase, dotProduct_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

end Flat

/-- **Flat at the corners is necessary where the partner's weight functions are linearly
independent** (one partner; `Γ v` is the sum over the interactions read there). The raw
B-spline basis is linearly independent on its base interval; that fact is cited, not proved
here. -/
theorem flat_corner_of_flat_slices_independent {ι Z V : Type*} [Fintype ι] [Fintype V]
    (e c : ι → ℝ) (Γ : V → ι → ℝ) (W : Z → V → ℝ)
    (hind : LinearIndependent ℝ fun v => fun z => W z v)
    (hc : e ⬝ᵥ c = 0)
    (hslices : ∀ z, e ⬝ᵥ (c + ∑ v, W z v • Γ v) = 0) :
    ∀ v, e ⬝ᵥ Γ v = 0 := by
  refine Fintype.linearIndependent_iff.mp hind (fun v => e ⬝ᵥ Γ v) ?_
  funext z
  have hz := hslices z
  rw [dotProduct_add, hc, zero_add, dotProduct_sum] at hz
  simpa [mul_comm] using hz

/-- **Counterexample: flat at each interaction's corners is not necessary.** The two
interactions of `interaction_rows_refuse_a_valid_fit` cancel at every partner value, so
every slice is flat (reading zero), yet neither interaction's corner is. Necessity holds for
the sum over the interactions read at a partner, not term by term. -/
theorem flat_at_each_corner_not_necessary :
    ∃ Γ : Fin 2 → Bool → ℝ,
      (∀ w : Bool → ℝ, ∑ k, ∑ v, w v * Γ k v = 0) ∧ Γ 0 true ≠ 0 ∧ Γ 1 true ≠ 0 := by
  refine ⟨![fun v => if v then 1 else 0, fun v => if v then -1 else 0], ?_, ?_, ?_⟩
  · intro w
    simp [Fin.sum_univ_two]
  · simp
  · simp

/-- **A flat row the basis absorbs holds whatever is fitted.** If the group's map `M` sends
the row `e` to zero, the row holds at `M *ᵥ x` for every `x`. A reaching flat stretch is put
into the interaction's projection so: a tensor's corner is `P₁ *ᵥ (C *ᵥ P₂ j)` with
`e ᵥ* P₁ = 0`, and a curve per level's is `P *ᵥ x` with `e ᵥ* P = 0`. -/
theorem flat_held_by_the_basis {ι θ : Type*} [Fintype ι] [Fintype θ]
    (e : ι → ℝ) (M : Matrix ι θ ℝ) (x : θ → ℝ) (h : e ᵥ* M = 0) : e ⬝ᵥ (M *ᵥ x) = 0 := by
  rw [dotProduct_mulVec, h, zero_dotProduct]

/-! ## 6. The corner form of each interaction class -/

section CornerForms

variable {ι : Type*} [Fintype ι]

/-- **Every input without the term drops out.** At fixed partners the fit at two values of
the term is `t + h + i` and `t' + h + i'`: the term, everything else, and the interactions
that contain the term. The step between them is the step of the term and those interactions
alone. With `i = i'` it is also why a stretch where a held curve stands still needs no rows:
the slice steps there as the slice without that curve does. -/
theorem other_terms_cancel (t t' h i i' : ℝ) :
    (t + h + i) - (t' + h + i') = (t + i) - (t' + i') := by ring

/-- **A tensor on centred margins is in corner form.** `B₁`, `B₂` are the raw basis rows of
the term and the partner at one point, `P₁`, `P₂` the margins' projections and `C` the
tensor's coefficient matrix. The term plus the tensor is the term's raw basis on
`c + ∑ j, B₂ j • Γ j` with `Γ j = P₁ C (P₂ j)`, the corner
`TensorInteraction._reach_corners` builds. The projections may have entries of either sign. -/
theorem tensor_slice_corner_form {α β W : Type*} [Fintype α] [Fintype β] [Fintype W]
    (B₁ c : ι → ℝ) (B₂ : W → ℝ) (P₁ : Matrix ι α ℝ) (P₂ : Matrix W β ℝ) (C : Matrix α β ℝ) :
    B₁ ⬝ᵥ c + (B₁ ᵥ* P₁) ⬝ᵥ (C *ᵥ (B₂ ᵥ* P₂)) =
      B₁ ⬝ᵥ (c + ∑ j, B₂ j • (P₁ *ᵥ (C *ᵥ P₂ j))) := by
  have hrow : B₂ ᵥ* P₂ = ∑ j, B₂ j • P₂ j := by
    ext i
    simp [vecMul, dotProduct, Finset.sum_apply]
  rw [dotProduct_add, ← dotProduct_mulVec, hrow, mulVec_sum, mulVec_sum]
  simp [mulVec_smul]

omit [Fintype ι] in
/-- **A factor partner in corner form.** A partner value may leave an interaction out (the
base level of a factor), so its weights sum to at most one. The missing weight sits on one
more corner, `Γ = 0` (`Corners.absent`), and the interaction is then in the corner form
`joint_slice_row` takes, beside whatever the other partners are. -/
theorem absent_corner_form {V : Type*} [Fintype V] (Γ : V → ι → ℝ) (w : V → ℝ)
    (hw : ∀ v, 0 ≤ w v) (hsum : ∑ v, w v ≤ 1) :
    ∃ w' : Option V → ℝ, (∀ o, 0 ≤ w' o) ∧ ∑ o, w' o = 1 ∧
      ∑ v, w v • Γ v = ∑ o : Option V, w' o • o.elim 0 Γ := by
  refine ⟨fun o => o.elim (1 - ∑ v, w v) w, fun o => ?_, ?_, ?_⟩
  · cases o with
    | none => exact sub_nonneg.mpr hsum
    | some v => exact hw v
  · simp [Fintype.sum_option]
  · simp [Fintype.sum_option]

/-- **A row passes through a group's linear map.** With corner vector `M *ᵥ x` for the
group's solver coefficients `x`, the row `a` on the corner is the row `a ᵥ* M` on `x`. So
centring, identifiability and whitening maps need no sign condition. -/
theorem row_through_map {θ : Type*} [Fintype θ] (a : ι → ℝ) (M : Matrix ι θ ℝ) (x : θ → ℝ) :
    a ⬝ᵥ (M *ᵥ x) = (a ᵥ* M) ⬝ᵥ x :=
  dotProduct_mulVec a M x

end CornerForms

/-- **A numeric partner's range is spanned by its two ends**, a single point included
(`NumericCategorical._reach_corners` takes `np.unique` of the two ends). -/
theorem interval_weights (lo hi x : ℝ) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    ∃ w0 w1 : ℝ, 0 ≤ w0 ∧ 0 ≤ w1 ∧ w0 + w1 = 1 ∧ x = w0 * lo + w1 * hi := by
  rcases eq_or_lt_of_le (hlo.trans hhi) with h | h
  · have hx : x = lo := le_antisymm (by rw [h]; exact hhi) hlo
    exact ⟨1, 0, zero_le_one, le_refl 0, by norm_num, by rw [hx]; ring⟩
  · have hpos : 0 < hi - lo := sub_pos.mpr h
    have hne : hi - lo ≠ 0 := hpos.ne'
    refine ⟨(hi - x) / (hi - lo), (x - lo) / (hi - lo), div_nonneg (sub_nonneg.mpr hhi) hpos.le,
      div_nonneg (sub_nonneg.mpr hlo) hpos.le, ?_, ?_⟩
    · field_simp
      ring
    · field_simp
      ring

section Numeric

variable {ι : Type*}

/-- A slope per level, `x • β`, at any `x` in the range is a weighted average of its two
corner vectors `lo • β` and `hi • β`. -/
theorem numeric_slice_between_ends (lo hi x : ℝ) (hlo : lo ≤ x) (hhi : x ≤ hi) (β : ι → ℝ) :
    ∃ w0 w1 : ℝ, 0 ≤ w0 ∧ 0 ≤ w1 ∧ w0 + w1 = 1 ∧ x • β = w0 • (lo • β) + w1 • (hi • β) := by
  obtain ⟨w0, w1, h0, h1, hs, hx⟩ := interval_weights lo hi x hlo hhi
  refine ⟨w0, w1, h0, h1, hs, ?_⟩
  rw [smul_smul, smul_smul, ← add_smul, ← hx]

/-- **Exact on the range.** A row holds at both ends of a numeric partner's range if and
only if it holds at every value in the range. -/
theorem end_rows_iff_range_rows [Fintype ι] (a c β : ι → ℝ) (b lo hi : ℝ) (hle : lo ≤ hi) :
    (b ≤ a ⬝ᵥ (c + lo • β) ∧ b ≤ a ⬝ᵥ (c + hi • β)) ↔
      ∀ x ∈ Set.Icc lo hi, b ≤ a ⬝ᵥ (c + x • β) := by
  constructor
  · rintro ⟨hlo, hhi⟩ x ⟨hx1, hx2⟩
    obtain ⟨w0, w1, h0, h1, hs, hx⟩ := interval_weights lo hi x hx1 hx2
    have e : a ⬝ᵥ (c + x • β) = w0 * (a ⬝ᵥ (c + lo • β)) + w1 * (a ⬝ᵥ (c + hi • β)) := by
      simp only [dotProduct_add, dotProduct_smul, smul_eq_mul]
      rw [hx]
      linear_combination (-(a ⬝ᵥ c)) * hs
    have hb : b = w0 * b + w1 * b := by rw [← add_mul, hs, one_mul]
    rw [e]
    linarith [mul_le_mul_of_nonneg_left hlo h0, mul_le_mul_of_nonneg_left hhi h1]
  · intro h
    exact ⟨h lo ⟨le_refl lo, hle⟩, h hi ⟨hle, le_refl hi⟩⟩

end Numeric

/-! ## 7. A corner whose curve is held -/

section Held

variable {ι K : Type*} [Fintype ι] [Fintype K]

/-- **What a cap reads on a slice with held curves.** `B n` is the term's raw basis at
training row `n`, `H k n` the basis corner `k`'s curve is scored on at that row (the term's
value held to the corner's range), `ρ` the rows' weights, and `Bx`, `Hx k` the same at the
point the cap is read. The slice minus its own training mean is the row
`Bx - mean B` on the term plus the row `Hx k - mean (H k)` on each corner: each curve
measured against its own mean, as `_SplineRows._cap_rows` states it. -/
theorem held_slice_minus_training_mean {N : Type*} [Fintype N]
    (ρ : N → ℝ) (B : N → ι → ℝ) (H : K → N → ι → ℝ)
    (Bx : ι → ℝ) (Hx : K → ι → ℝ) (c : ι → ℝ) (Γ : K → ι → ℝ) :
    (Bx ⬝ᵥ c + ∑ k, Hx k ⬝ᵥ Γ k) - ∑ n, ρ n * (B n ⬝ᵥ c + ∑ k, H k n ⬝ᵥ Γ k) =
      (Bx - ∑ n, ρ n • B n) ⬝ᵥ c + ∑ k, (Hx k - ∑ n, ρ n • H k n) ⬝ᵥ Γ k := by
  have h1 : (∑ n, ρ n • B n) ⬝ᵥ c = ∑ n, ρ n * (B n ⬝ᵥ c) := by
    simp [sum_dotProduct]
  have h2 : ∀ k, (∑ n, ρ n • H k n) ⬝ᵥ Γ k = ∑ n, ρ n * (H k n ⬝ᵥ Γ k) := fun k => by
    simp [sum_dotProduct]
  have h3 : ∑ n, ρ n * (B n ⬝ᵥ c + ∑ k, H k n ⬝ᵥ Γ k) =
      ∑ n, ρ n * (B n ⬝ᵥ c) + ∑ k, ∑ n, ρ n * (H k n ⬝ᵥ Γ k) := by
    simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]
  simp only [sub_dotProduct, h1, h2, h3, Finset.sum_sub_distrib]
  ring

end Held

/-- **A direction rule across the end of a hold.** A slice that rises on the stretch before
a point and on the stretch after it rises on both together. -/
theorem monotoneOn_of_two_stretches {f : ℝ → ℝ} {a m b : ℝ} (ham : a ≤ m) (hmb : m ≤ b)
    (hl : MonotoneOn f (Set.Icc a m)) (hr : MonotoneOn f (Set.Icc m b)) :
    MonotoneOn f (Set.Icc a b) := by
  have h := hl.union_right hr (isGreatest_Icc ham) (isLeast_Icc hmb)
  rwa [Set.Icc_union_Icc_eq_Icc ham hmb] at h

/-- **A curvature rule across the end of a hold.** A slice convex on the stretch before `m`
and on the stretch after it, whose slope from the left at `m` is at most its slope from the
right, is convex on both together. A concave rule is this one on `-f`. -/
theorem convexOn_of_bend {f : ℝ → ℝ} {a m b L R : ℝ} (ham : a ≤ m) (hmb : m ≤ b)
    (hl : ConvexOn ℝ (Set.Icc a m) f) (hr : ConvexOn ℝ (Set.Icc m b) f)
    (hL : HasDerivWithinAt f L (Set.Iio m) m) (hR : HasDerivWithinAt f R (Set.Ioi m) m)
    (hLR : L ≤ R) : ConvexOn ℝ (Set.Icc a b) f := by
  have hLs : ∀ u, a ≤ u → u < m → (f m - f u) / (m - u) ≤ L := by
    intro u hau hum
    have h := hl.slope_le_of_hasDerivWithinAt_Iio ⟨hau, hum.le⟩ ⟨ham, le_refl m⟩ hum hL
    rwa [slope_def_field] at h
  have hRs : ∀ u, m < u → u ≤ b → R ≤ (f u - f m) / (u - m) := by
    intro u hmu hub
    have h := hr.le_slope_of_hasDerivWithinAt_Ioi ⟨le_refl m, hmb⟩ ⟨hmu.le, hub⟩ hmu hR
    rwa [slope_def_field] at h
  refine convexOn_of_slope_mono_adjacent (convex_Icc a b) ?_
  intro x y z hx hz hxy hyz
  rcases lt_trichotomy y m with hym | hym | hym
  · rcases le_or_gt z m with hzm | hzm
    · exact hl.slope_mono_adjacent ⟨hx.1, (hxy.trans hym).le⟩
        ⟨hx.1.trans (hxy.trans hyz).le, hzm⟩ hxy hyz
    · have h1 := hl.slope_mono_adjacent (x := x) (y := y) (z := m)
        ⟨hx.1, (hxy.trans hym).le⟩ ⟨ham, le_refl m⟩ hxy hym
      have h4 : (f m - f y) / (m - y) ≤ (f z - f m) / (z - m) :=
        (hLs y (hx.1.trans hxy.le) hym).trans (hLR.trans (hRs z hzm hz.2))
      have hmy : 0 < m - y := sub_pos.mpr hym
      have hzm' : 0 < z - m := sub_pos.mpr hzm
      have hzy : 0 < z - y := sub_pos.mpr hyz
      rw [div_le_div_iff₀ hmy hzm'] at h4
      refine h1.trans ?_
      rw [div_le_div_iff₀ hmy hzy]
      nlinarith [h4]
  · rw [hym] at hxy ⊢
    rw [hym] at hyz
    exact (hLs x hx.1 hxy).trans (hLR.trans (hRs z hyz hz.2))
  · rcases le_or_gt m x with hmx | hxm
    · exact hr.slope_mono_adjacent ⟨hmx, (hxy.trans hyz).le.trans hz.2⟩
        ⟨hym.le.trans hyz.le, hz.2⟩ hxy hyz
    · have h1 := hr.slope_mono_adjacent (x := m) (y := y) (z := z)
        ⟨le_refl m, hmb⟩ ⟨hym.le.trans hyz.le, hz.2⟩ hym hyz
      have h4 : (f m - f x) / (m - x) ≤ (f y - f m) / (y - m) :=
        (hLs x hx.1 hxm).trans (hLR.trans (hRs y hym (hyz.le.trans hz.2)))
      have hmx : 0 < m - x := sub_pos.mpr hxm
      have hym' : 0 < y - m := sub_pos.mpr hym
      have hyx : 0 < y - x := sub_pos.mpr hxy
      rw [div_le_div_iff₀ hmx hym'] at h4
      refine le_trans ?_ h1
      rw [div_le_div_iff₀ hyx hym']
      nlinarith [h4]

/-- **The bend row where a curve stops moving.** A level's curve `g` is read at `min x m`, so
past `m` it stands still. If the rest of the slice `f` is convex past `m`, the slice is
convex before it, `f` does not bend down at `m` (its one-sided slopes there are `f₁ ≤ f₂`)
and the curve's own slope there is not positive, the slice is convex on both stretches. The
last condition is the row `_SplineRows.bend_rows` adds at a hold's upper end. -/
theorem convexOn_of_hold_above {f g : ℝ → ℝ} {a m b f₁ f₂ g' : ℝ} (ham : a ≤ m) (hmb : m ≤ b)
    (hmoving : ConvexOn ℝ (Set.Icc a m) (f + g)) (hstill : ConvexOn ℝ (Set.Icc m b) f)
    (hf₁ : HasDerivWithinAt f f₁ (Set.Iio m) m) (hf₂ : HasDerivWithinAt f f₂ (Set.Ioi m) m)
    (hf : f₁ ≤ f₂) (hg : HasDerivWithinAt g g' (Set.Iio m) m) (hbend : g' ≤ 0) :
    ConvexOn ℝ (Set.Icc a b) fun x => f x + g (min x m) := by
  refine convexOn_of_bend (L := f₁ + g') (R := f₂) ham hmb ?_ ?_ ?_ ?_ (by linarith)
  · refine hmoving.congr fun x hx => ?_
    simp [min_eq_left hx.2]
  · refine (hstill.add_const (g m)).congr fun x hx => ?_
    simp [min_eq_right hx.1]
  · refine (hf₁.add hg).congr (fun x hx => ?_) ?_
    · simp [min_eq_left (le_of_lt (Set.mem_Iio.mp hx))]
    · simp
  · refine (hf₂.add_const (g m)).congr (fun x hx => ?_) ?_
    · simp [min_eq_right (le_of_lt (Set.mem_Ioi.mp hx))]
    · simp

/-- **The bend row where a curve starts to move**: `convexOn_of_hold_above` at a hold's lower
end, where the curve's own slope must not be negative. -/
theorem convexOn_of_hold_below {f g : ℝ → ℝ} {a m b f₁ f₂ g' : ℝ} (ham : a ≤ m) (hmb : m ≤ b)
    (hstill : ConvexOn ℝ (Set.Icc a m) f) (hmoving : ConvexOn ℝ (Set.Icc m b) (f + g))
    (hf₁ : HasDerivWithinAt f f₁ (Set.Iio m) m) (hf₂ : HasDerivWithinAt f f₂ (Set.Ioi m) m)
    (hf : f₁ ≤ f₂) (hg : HasDerivWithinAt g g' (Set.Ioi m) m) (hbend : 0 ≤ g') :
    ConvexOn ℝ (Set.Icc a b) fun x => f x + g (max x m) := by
  refine convexOn_of_bend (L := f₁) (R := f₂ + g') ham hmb ?_ ?_ ?_ ?_ (by linarith)
  · refine (hstill.add_const (g m)).congr fun x hx => ?_
    simp [max_eq_right hx.2]
  · refine hmoving.congr fun x hx => ?_
    simp [max_eq_left hx.1]
  · refine (hf₁.add_const (g m)).congr (fun x hx => ?_) ?_
    · simp [max_eq_right (le_of_lt (Set.mem_Iio.mp hx))]
    · simp
  · refine (hf₂.add hg).congr (fun x hx => ?_) ?_
    · simp [max_eq_left (le_of_lt (Set.mem_Ioi.mp hx))]
    · simp

end SuperGLM

#print axioms SuperGLM.slice_reading_of_corner_readings
#print axioms SuperGLM.corner_rows_iff_slack
#print axioms SuperGLM.joint_slice_row
#print axioms SuperGLM.rows_one_interaction_at_a_time_not_sufficient
#print axioms SuperGLM.weights_of_either_sign_not_sufficient
#print axioms SuperGLM.corner_row_of_slice_rows
#print axioms SuperGLM.corner_rows_iff_slice_rows
#print axioms SuperGLM.unattained_corner_row_not_necessary
#print axioms SuperGLM.padded_quadratic_row_not_necessary
#print axioms SuperGLM.own_row_of_centred_corners
#print axioms SuperGLM.absent_combination_row_is_own_row
#print axioms SuperGLM.reaching_fits_subset_own_fits
#print axioms SuperGLM.own_row_not_implied_by_end_rows
#print axioms SuperGLM.shared_partner_slice
#print axioms SuperGLM.slice_row_of_partner_rows
#print axioms SuperGLM.partner_rows_of_interaction_rows
#print axioms SuperGLM.partner_rows_iff_slice_rows
#print axioms SuperGLM.interaction_rows_refuse_a_valid_fit
#print axioms SuperGLM.flat_on_every_joint_slice
#print axioms SuperGLM.flat_corner_of_flat_slices_attained
#print axioms SuperGLM.flat_corner_of_flat_slices_independent
#print axioms SuperGLM.flat_at_each_corner_not_necessary
#print axioms SuperGLM.flat_held_by_the_basis
#print axioms SuperGLM.other_terms_cancel
#print axioms SuperGLM.tensor_slice_corner_form
#print axioms SuperGLM.absent_corner_form
#print axioms SuperGLM.row_through_map
#print axioms SuperGLM.interval_weights
#print axioms SuperGLM.numeric_slice_between_ends
#print axioms SuperGLM.end_rows_iff_range_rows
#print axioms SuperGLM.held_slice_minus_training_mean
#print axioms SuperGLM.monotoneOn_of_two_stretches
#print axioms SuperGLM.convexOn_of_bend
#print axioms SuperGLM.convexOn_of_hold_above
#print axioms SuperGLM.convexOn_of_hold_below
