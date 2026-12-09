# Shape rules that reach interactions: what is proved

Date: 2026-12-09. Read against `ed837b5b8` on `feat/rules-reach-interactions`.
Proofs: [ShapeReach.lean](lean-gaussian-certificate/ShapeReach.lean), Lean 4.36.0 with
Mathlib v4.36.0.

`C.increasing.with_interactions` says that a term rises on its own, and that the term
together with every interaction containing it rises too, whatever the other inputs are. The
same word works on the other rules. This note says which parts of that are proved, and what
the documentation may claim.

## In short

- **The rule holds everywhere between the points where it is imposed.** The fit imposes it at
  finitely many combinations of the partners' values. That is enough for every other
  combination inside the fitted ranges. Proved.
- **Across factors, and across a numeric partner's training range, the added rows ask for no
  more than the rule's own rows do.** Proved.
- **Across a spline partner they ask for a little more than needed.** Such a fit keeps the
  rule, but some fits that keep it are refused. Proved, by an example.
- **Four claims in the build plan's text were too strong.** Each has a counterexample below.
  The code as built relies on none of them.

Every theorem is about real numbers. None says that the code builds these rows correctly
(the tests do that), or what the solver's rounding does.

## Words used here

- **Slice**: the curve you get by holding every other input fixed and moving the term.
- **Partner**: another input that shares an interaction with the term.
- **Rule row**: one linear inequality on a curve's coefficients. A rule is a set of them.
- **Corner**: a partner's coefficient or level. A slice is a weighted average of corners, with
  weights that are not negative and sum to one for each partner.
- **Reaching rows**: the rule's rows, stated at every combination of the partners' corners.
- **Held curve**: a level with nothing but zero responses past some value has its interaction
  curve kept constant from there.

## What the documentation may say

1. Holding everything else fixed, the prediction keeps the rule as this term moves, on the
   scale of the linear predictor and inside the fitted ranges of the term and its partners.
2. It holds for the term and all its interactions together, not only one at a time.
3. The term's own curve keeps the rule too.
4. Where the partners are factors, or numeric inputs with a slope per level, the added rows
   are exact: they refuse no fit whose every slice meets the term's own rows. A level whose
   curve is held past a point is the exception: the rule holds there, and exactness is not
   claimed.
5. Where a partner is a spline, the rule holds but is imposed on the safe side.
6. A cap that reaches a slope per level holds on the numeric input's whole training range.
7. A reaching flat stretch is flat in every slice.

## What it may not say

1. That the rows are exact when a partner is a spline, or that a whole-range direction rule is
   exact up to degree 2. On the padded knots `ps` and `bs` use, a rising quadratic can fail it.
2. That each interaction keeps the rule by itself. Only the total does. An interaction may fall
   where the term rises enough to cover it.
3. That a flat stretch needs each interaction to be flat. Two can cancel.
4. That adding the word only tightens the same fit. For a `cr` term the interactions also move
   to the term's own basis, so the two fits are not nested.
5. That the rule holds past the fitted ranges with `extrapolation="extend"`, or that a
   curvature rule survives the join to a clipped tail.
6. That it holds when the term's column also feeds the offset.
7. How much the safe side costs. The 2 to 4% in the build plan is one fixture's measurement.

## The statements

All 35 are proved. The names are in the namespace `SuperGLM`.

### The rule holds between the corners

| What it says | Lean name |
|---|---|
| If a row's reading is at least its bound at every combination of corners, it is at least its bound at every weighted average of them | `slice_reading_of_corner_readings` |
| The same for coefficients: the row holds on every slice | `joint_slice_row` |
| The rows at all combinations say the same as one extra variable per partner, with rows that add instead of multiply | `corner_rows_iff_slack` |
| Counterexample: rows on one interaction at a time are not enough. Also why a term crossed with itself is refused | `rows_one_interaction_at_a_time_not_sufficient` |
| Counterexample: weights that may be negative are not enough. Why a `cr_cardinal` partner is refused | `weights_of_either_sign_not_sufficient` |

### Where the rows are exact

| What it says | Lean name |
|---|---|
| If the row holds on the slice of every input, it holds at each combination of corners some input sits on | `corner_row_of_slice_rows` |
| If every combination is some input's, the rows hold exactly when the row holds on every slice | `corner_rows_iff_slice_rows` |
| Counterexample: a spline partner's middle corner can fail a row that every slice meets | `unattained_corner_row_not_necessary` |
| Counterexample: `x ^ 2` rises on the term's range, and on padded quadratic knots its first direction row fails | `padded_quadratic_row_not_necessary` |

### The term's own rows

| What it says | Lean name |
|---|---|
| If each partner's corners average to zero, as a tensor's do, the reaching rows imply the term's own | `own_row_of_centred_corners` |
| Counterexample: a slope per level on [1, 2] can meet its cap at both ends while the level's own effect breaks it. Why the own rows are kept | `own_row_not_implied_by_end_rows` |
| With every interaction absent, the reaching row is the own row | `absent_combination_row_is_own_row` |
| On one basis, adding the reaching rows only restricts the fit | `reaching_fits_subset_own_fits` |

### Two interactions with one partner

| What it says | Lean name |
|---|---|
| Interactions read at one partner add up to one set of corners | `shared_partner_slice` |
| Rows over the partners' corners are enough, however many interactions share a partner | `slice_row_of_partner_rows` |
| Rows that give each interaction its own corner imply them | `partner_rows_of_interaction_rows` |
| By partner, the rows are exact where each combination is some input's | `partner_rows_iff_slice_rows` |
| Counterexample: by interaction, they refuse a fit that keeps the rule | `interaction_rows_refuse_a_valid_fit` |

### A flat stretch

| What it says | Lean name |
|---|---|
| Flat for the term and at every corner is flat on every slice | `flat_on_every_joint_slice` |
| A stretch built flat into a basis stays flat at every coefficient | `flat_held_by_the_basis` |
| With factor partners that have a base, flat slices need flat corners | `flat_corner_of_flat_slices_attained` |
| With one partner whose basis functions are linearly independent, the same | `flat_corner_of_flat_slices_independent` |
| Counterexample: not for each interaction separately | `flat_at_each_corner_not_necessary` |

### Each kind of interaction

| What it says | Lean name |
|---|---|
| A tensor has corners, whatever the signs in its centring | `tensor_slice_corner_form` |
| A factor with a base level has corners, the base's being zero | `absent_corner_form` |
| A row passes through a group's centring and whitening maps | `row_through_map` |
| Every value in a range is a weighted average of its ends, a one-point range included | `interval_weights` |
| So a slope per level has two corners | `numeric_slice_between_ends` |
| A row at both ends holds exactly when it holds on the range | `end_rows_iff_range_rows` |
| Every input without the term drops out of a comparison | `other_terms_cancel` |

### A level whose curve is held past a point

| What it says | Lean name |
|---|---|
| The cap's row, each curve measured against its own average over the training rows | `held_slice_minus_training_mean` |
| A curve that rises on two touching stretches rises on both together | `monotoneOn_of_two_stretches` |
| A curve convex on two touching stretches, whose slope does not drop at the join, is convex on both | `convexOn_of_bend` |
| At a hold's upper end, that asks the held curve's slope not to be positive | `convexOn_of_hold_above` |
| At its lower end, not to be negative | `convexOn_of_hold_below` |

## Cell by cell

"Exact" and "safe side" here are about the other input, the partner. Along the term itself a
reaching rule is as exact as the plain rule, which is older theory and is not proved here: on
the safe side for a direction rule on a smooth curve, and exact for a cap or a step limit on
levels.

| Interaction | Rule on | Across the partner | From |
|---|---|---|---|
| `TensorInteraction`, either margin, decomposed or not | a spline or ordered term | Safe side | `joint_slice_row`, `tensor_slice_corner_form`, `unattained_corner_row_not_necessary` |
| `SplineCategorical` | the spline or ordered side | Exact | `corner_rows_iff_slice_rows`, `absent_corner_form` |
| `SplineCategorical`, a level whose curve is held | the spline or ordered side | Holds; exactness not claimed | the held-curve statements |
| `SplineCategorical` | the factor (a cap) | Safe side | `joint_slice_row`, `unattained_corner_row_not_necessary` |
| `NumericCategorical` | the factor (a cap) | Exact on the training range | `end_rows_iff_range_rows` |
| `CategoricalInteraction` | either factor (a cap) | Exact | `corner_rows_iff_slice_rows` |
| Any of these | a flat stretch | Holds. Exact for the interactions read at one partner taken together, when the partners are all factors or there is one spline partner | the flat-stretch statements |
| Several at once | any | The weakest of the partners: one spline partner puts the rows on the safe side | `partner_rows_iff_slice_rows` |

Two limits on "exact":

- It treats every combination of levels as an input the model may be asked about, observed or
  not.
- It needs the interactions on one column to list the same levels with the same base. Where
  they differ, the code gives them separate corners, and the rows ask for more than needed.

Not covered by any statement: a `FactorSmooth`, a capped factor with a polynomial per level, a
term crossed with itself, a custom spline class, a tensor with its own knots, and a stretch on
the ruled term's own interaction. The fit refuses all of these, or does not offer them.

## The claims that were too strong

| The plan said | Counterexample | What holds instead |
|---|---|---|
| A whole-range direction rule is exact up to degree 2 | `padded_quadratic_row_not_necessary` | Safe side on padded quadratic knots |
| The term's own rows are implied by the reaching rows | `own_row_not_implied_by_end_rows` | Only where each partner's corners average to zero (`own_row_of_centred_corners`). The fit keeps the own rows |
| Across a factor the rows are exact, over interactions | `interaction_rows_refuse_a_valid_fit` | Exact over partners (`partner_rows_iff_slice_rows`), which is how the fit builds them |
| A flat stretch needs every interaction's corners flat | `flat_at_each_corner_not_necessary` | True of their sum at one partner, with the conditions above |

None of the plan's eight drafted Lean statements was false. The third, on necessity, assumed
the rule at every possible set of weights, which no model supplies;
`corner_row_of_slice_rows` assumes it only at weights an input can have.

## What is cited, not proved

- B-spline functions are not negative, sum to one and are linearly independent on their base
  interval (de Boor, *A Practical Guide to Splines*; Lyche and Mørken, *Spline Methods*).
- Rows on a curve's coefficients give the curve its shape. This is the theory behind the plain
  rules, from the same two books.
- Rows of this kind on one tensor's coefficients are Bollaerts, Eilers and Van Mechelen (2006)
  and Hofner, Kneib and Hothorn (2016, arXiv 1403.7118, section 4.3), who also say the whole
  surface must be constrained. The repository's
  [literature sweep](2026-11-02-shape-constraints-literature-sweep.md) (section 2) found no
  published treatment of rows on the sum of separately centred terms. That search was not
  repeated. The argument is elementary: a linear function on a polytope is least at a corner.

## Checking it

From `notes/research/lean-gaussian-certificate/`, on this machine:

```sh
/home/max/.elan/bin/lake build ShapeReach
/home/max/.elan/bin/lake build
```

The file has no `sorry`, no `admit` and no `native_decide`. `#print axioms` on every theorem
shows only `propext`, `Classical.choice` and `Quot.sound`. No CI job builds the project.
