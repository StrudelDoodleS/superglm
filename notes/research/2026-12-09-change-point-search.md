# Change points: what the search rests on

Date: 2026-12-09. Repository base: `c1bd4781f`.

`sg.change_point()` is a position the fit finds, used as the end of a shape rule's stretch. The
fit holds its smoothing, refits the model at every combination of positions, and chooses one
([change_point_search.py](../../src/superglm/solvers/change_point_search.py)). A position is in
the set that fits about as well when its criterion is within 3.84 dispersions of the best one's.
Without a nested change point the best fit is chosen. A nested one, whose rule on one side
implies its rule on the other, takes its longest stretch in that set.

The positions are the term's knots and the two ends of its range, so the curves searched contain
the ones with no turn and no level stretch. Without the ends, a level stretch asked of an input
whose effect is a straight line took the effect away: the smoothing, chosen without the rule, left
the curve no room to bend, every position fitted about 128 worse than no level stretch at all, and
the longest of them was used (2026-12-10). Where `within=` keeps the search from the end, the
smoothing is chosen with the level stretch that every position has in the basis.

The search has no shortcut to justify: every number it reports is a refit's own. What is left
to state is about the rules.

## Proved

[ShapeChangePoint.lean](lean-gaussian-certificate/ShapeChangePoint.lean), over the real numbers,
on Lean's standard axioms `propext`, `Classical.choice` and `Quot.sound` alone.

| Theorem | Statement | What uses it |
|---|---|---|
| `opposite_rows_iff` | `E b >= 0` and `-E b >= 0` hold together exactly when `E b = 0` | a level stretch that ends at a found position is held by rows, not in the basis |
| `opposite_rows_hold_level` | a curve whose slope on `[lo, hi]` is `sum_i (E b)_i N_i` is level there when both sets of rows hold | the same |
| `slope_zero_at_turn` | a curve that falls up to `c`, rises after it and has a slope at `c` has slope zero there | a turn |
| `curvature_zero_at_bend` | a slope that rises up to `c`, falls after it and has a derivative at `c` has derivative zero there | a bend |

## Cited

- The rows a rule on a stretch builds are sufficient for the rule there: knot insertion and the
  partition of unity (Lyche and Mørken, *Spline Methods*, ch. 4; as
  [_shape_rule_rows.py](../../src/superglm/features/_shape_rule_rows.py) cites).
- Comparing a finite set of positions on one criterion and keeping the best is the standard
  estimator of a mode, an inflection or a kink. The sources were not reopened for this note.

## Unproved

- **Nothing here gives coverage.** 3.84 is a conventional cut-off. No theory was found for the
  set of positions under a smoothing penalty, a log link, an offset or a dispersion.
- **A knee's cost is never negative** because the rows of the fit it is measured from, where the
  stronger rule has no stretch, hold every coefficient vector the rows of the fit at the position
  do. That is clear for the shapes. For the rows the package builds it is checked by test and not
  proved.
- **A shorter stretch need not fit better.** The shapes are nested and the rows built for them are
  not always: a term on 46 ordered levels has a typed fit that worsens as its stretch shortens.
  Nothing in the search assumes otherwise.
- **A refit is the best its engine finds.** Where a likelihood has several local optima, a refit
  that converged may not be the best one at its positions.
