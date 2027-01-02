// @ts-check

/** @typedef {'editor'|'assess'|ReportName|AddedGraphKey|'risk'} AppView */
/** @typedef {'select'|'move'|'zoom'|'handles'|'knots'} EditorMode */
/** @typedef {'chart'|'table'} TermView */
/** @typedef {'idle'|'running'|'error'} MutationStatus */
/** @typedef {'idle'|'queued'|'updating'|'current'|'stale'|'error'} EvidenceStatus */
/** @typedef {'validation'|'cv'|'final'|'diagnose'} ReportView a report drawn by renderReport */
/**
 * A check shown by default, with an evidence panel of its own, drawn by its own view.
 * @typedef {'check_pit'|'check_ae'|'check_mean'|'check_residuals'|'check_calibration'|'check_qq'} CheckReport
 */
/**
 * A graph the analyst adds from "+", with its arguments (`GRAPH_ARGUMENTS`): inputs of the model,
 * a threshold, the column that splits the gap, or none.
 * @typedef {'check_residual_map'|'check_worm'|'check_exceedance'|'check_compare'|'check_threshold_calibration'} AddedCheck
 */
/**
 * A facet: a body of an added graph asked apart from it, drawn in its large view in one of its
 * modes (`GRAPH_FACETS`). It is never a view, never offered and never in the choice.
 * @typedef {'check_compare_threshold'} FacetKind
 */
/**
 * A facet's key: its parent's key with the facet's kind in place of the parent's (`facetKey`).
 * @typedef {`${FacetKind}:${string}`} FacetKey
 */
/** @typedef {'check_residual_map'|'check_worm'} InputCheck an added check whose arguments are the model's inputs */
/** @typedef {CheckReport|AddedCheck} GraphKind every check a graph in Assess draws */
/**
 * An added graph: its kind and its arguments, each URI-encoded and joined by "|" (`graphKey`).
 * @typedef {`${AddedCheck}:${string}`} AddedGraphKey
 */
/**
 * What an added check reads: `columns`, distinct inputs of the model; `threshold`, one number in
 * its canonical text (`canonicalThreshold`); `split`, a column of the rows, or none; or `none`,
 * nothing. `min` and `max` bound how many; a `single` kind is added once per choice.
 * @typedef {{kind:'columns'|'threshold'|'split'|'none', min:number, max:number, single?:boolean}} GraphArguments
 */
/** @typedef {CheckReport|AddedGraphKey} GraphKey a graph in Assess: a default check by its name, an added one by its key */
/** @typedef {ReportView|CheckReport} ReportName every panel asked through /report by its name alone */
/** @typedef {'metrics'|'summary'|ReportName} EvidencePanel */
/** @typedef {EvidencePanel|AddedGraphKey|FacetKey} EvidenceKey a panel's evidence, an added graph's or a facet's */
/** @typedef {{name:string, kind:"number"|"levels"}} CheckInput an input a check can read, as the snapshot lists it */
/** @typedef {'count'|'amount'} ResponseKind whether the family's outcome is a count of events or an amount */
/** @typedef {'expanded'|'grouped'} SummaryLevelDisplay */
/**
 * @typedef {Object} SummaryPayload
 * @property {boolean} available
 * @property {SummaryLevelDisplay} [level_display]
 * @property {string} [source]
 * @property {string} [label]
 * @property {string} [note]
 * @property {string} [error]
 * @property {string} [html]
 * @property {Record<string, unknown>} [compact]
 */
/**
 * One action on the session's timeline, oldest first. The "marker" entry is
 * the current position: Undo takes the entry before it, and the `redo`
 * entries after it are what Redo would put back, in that order. A structural
 * change is a "pending" entry, with status "waiting" until a Refit applies it
 * and "applied" after. Read the status, not the kind.
 * @typedef {Object} TimelineEntry
 * @property {"edit"|"structural"|"pending"|"marker"} kind
 * @property {string} [operation]
 * @property {string|null} [term]
 * @property {string} [label]
 * @property {number} [n_points]
 * @property {Record<string, unknown>} [params]
 * @property {string} [hash]
 * @property {boolean} [redo]
 * @property {string} [id] the step's short id: 7 hex digits
 * @property {number} [time] when the step was made, in Unix seconds
 * @property {string|null} [note] the analyst's note, saved with the exported model
 * @property {"applied"|"waiting"|"edit"} [status]
 * @property {string|null} [predictor] SuperLSS only: the family parameter the step acted in
 * @property {string|null} [predictor_label] SuperLSS and splice only: the history chip: "Mean", "CV" or "1/θ";
 *   null for a splice's chance above the threshold
 * @property {"average"|"spread"} [predictor_role] SuperLSS only: the chip's colour group; an entry without one is read from the chip text
 * @property {string} [term_label] SuperLSS only: the bare feature name, without its parameter prefix
 * @property {boolean} [display_decreasing] SuperLSS only: the shown curve falls as the recorded effect rises
 * @property {SplicePiece|null} [piece] splice only: the piece the step acted in; its `predictor` is the
 *   splice's own ("body.mean"), and `predictor_label` is null for the chance above the threshold;
 *   null on a Revert, which acts in every piece
 * @property {string|null} [piece_label] splice only: the piece's name, which the history chip leads
 *   with; null on a Revert
 */
/**
 * @typedef {Object} GroupDisplayPayload
 * @property {boolean} available
 * @property {string} default_mode
 * @property {Record<string, unknown>|null} collapsed
 */
/**
 * @typedef {Object} ImpactPayload
 * @property {number} [weighted_mean_relativity]
 * @property {number} [weighted_mean_display] additive terms only: the weighted mean edit, an amount
 * @property {number} [total_weight]
 * @property {number} [selected_weight_share]
 */
/**
 * @typedef {Object} TermReference
 * @property {string} level
 * @property {'most_exposed'|'first'|'pinned'|'kept'} policy
 */
/**
 * A term's shape rules as written (``text``, such as "increasing & cap(0.8, 1.25)").
 * ``fit`` says the fit enforces them rather than repairing the curve after it; ``kept``
 * that hand edits are kept inside them, which a SuperLSS term's are.
 * @typedef {Object} TermRules
 * @property {string} text
 * @property {boolean} fit
 * @property {boolean} kept
 */
/**
 * A place the next Refit finds, between two ends or anywhere on the curve.
 * @typedef {{find:[number|string, number|string]|null, name:string}} SoughtPlace
 */
/**
 * Where the fit holds the curve to a rule (Python's `binding_marks`): places and stretches, each
 * with the side of the rule met there, and a note that says what they mean or why there are none.
 * @typedef {{available:boolean, points:{x:number, boundary:string}[],
 *   spans:{lo:number, hi:number, boundary:string}[], note:string}} RuleBinding
 */
/**
 * One rule's bracket: the rule as the chip has it, that without its stretch, and the ends of the
 * stretch, x values or levels, null where it is open. One ``waiting`` for a Refit may end at a
 * place to find.
 * ``index`` is its rule's among those the term declares. ``binding`` is absent where the curve
 * drawn is not the fit's. An anchor has a point ``at`` and its relativity ``value`` in place of a
 * stretch.
 * @typedef {{text:string, label:string, lo:number|string|SoughtPlace|null,
 *   hi:number|string|SoughtPlace|null, index:number, waiting?:true, binding?:RuleBinding,
 *   at?:number, value?:number}} RuleMark
 */
/**
 * A jump or a kink, with its size as a label and in words; one ``waiting`` for a Refit has none.
 * ``index`` is its point's among those the term declares.
 * @typedef {{kind:string, at:number, title:string, label:string, sentence:string, index:number|null,
 *   waiting?:undefined}|{kind:string, at:number|SoughtPlace, index:number, waiting:true}} PointMark
 */
/**
 * What the palette's Rules row offers on a term (Python's `rule_tools`): the rules it takes, the
 * sentence why one is off, whether it takes a jump or a kink and is used by an interaction, an
 * ordered term's levels in its own order as stretch ends name them (``axis``), the cap and step
 * limit its fit already meets, the sentences for a selection an icon cannot use, the term's
 * Python, and whether a cap's bounds are drawn on the y-axis, which holds where the curve is drawn
 * on the scale a cap holds on (``cap_handles``). A ``reason`` in place of the rest where it takes
 * none as its waiting changes leave it.
 * @typedef {{points:boolean, reaches:boolean, axis:string[]|null, cap_handles:boolean}} RuleReach
 * @typedef {RuleReach & ({available:true, kinds:string[], refused:Record<string, string>,
 *   defaults:{cap:(number|null)[]|null, max_step?:{bounds:number[], per:number|null}},
 *   say:{anchor:string, flat:string, found:string, reach:string, copy:string, order:string}, python:string}
 *   |{available:false, reason:string})} RuleTools
 */
/**
 * What the palette acts on: the selected points, a rule picked by its bracket, or a rule's end
 * or a jump or kink picked by its diamond (``state/subject.js``).
 * @typedef {{kind:"none"}|{kind:"points"}|{kind:"rule", term:string, index:number}
 *   |{kind:"end", term:string, list:"rules"|"points", index:number, side:"lo"|"hi"|"at"}} Subject
 */
/**
 * ``declared`` is the rules and points as a "rules" change takes them.
 * @typedef {{rules:RuleMark[], held:boolean|null, found:FoundMark[],
 *   declared:{rules:object[], points:object[]}}} TermMarks
 */
/**
 * The search for a change point, with a place (Python's `FoundChangePoint.to_dict()`). Each
 * position's ``criterion`` is how much worse it fits than the best; null where none was fitted.
 * @typedef {Object} FoundMark
 * @property {string} key the change point's name, as a place in ``declared`` names it
 * @property {number|string} position
 * @property {string} label
 * @property {number} cutoff the most ``criterion`` may be to fit about as well
 * @property {Array<{position:number|string, label:string, criterion:number|null, about_as_well:boolean|null}>} positions
 * @property {string[]} sentences what the summary says of it
 */
/**
 * A range of a term pinned to a polynomial. Edges are x values on a numeric
 * term and band labels on an ordered one; degree 0-3 is Flat, Line,
 * Quadratic or Cubic, which ``label`` names. ``join`` is how the range meets
 * the free curve at its edges: "tangent", or "kink" (Corner).
 * @typedef {Object} ShapedRange
 * @property {number|string} lo
 * @property {number|string} hi
 * @property {number} degree
 * @property {string} label
 * @property {"tangent"|"kink"} [join]
 */
/**
 * How many values a numeric term's refit sees, per grid point: ``below[k]``
 * under the lower edge a selection starting at k snaps to, ``through[k]`` up
 * to the upper edge one ending at k snaps to.
 * @typedef {Object} ShapeSupport
 * @property {number[]} below
 * @property {number[]} through
 */
/**
 * The palette's shape state for a term: the ranges in force, the hover
 * reason when the term cannot take one, a numeric term's support counts and
 * an ordered term's special levels, which no range can cover.
 * @typedef {Object} TermShape
 * @property {boolean} available whether a new range can be drawn on the term
 *   as its waiting changes leave it
 * @property {string|null} reason
 * @property {ShapedRange[]} ranges
 * @property {ShapeSupport|null} support
 * @property {string[]} specials
 * @property {string[]} [returnable] the special levels that can go back on the
 *   curve: those a structural step took off it, not those the code declares
 * @property {("tangent"|"kink")[]} [joins] the joins the term can take
 * @property {string|null} [join_reason] why a join is missing from ``joins``
 */
/** @typedef {"collapse"|"ungroup"|"set_reference"|"shape"|"special"|"on_curve"|"knots"|"basis"|"rules"} StagedOperation */
/**
 * How a spline's knots are placed: a rule, or "explicit" positions (set in
 * code, or by hand in the editor).
 * @typedef {"uniform"|"quantile"|"quantile_rows"|"quantile_tempered"|"explicit"} KnotStrategy
 */
/** @typedef {Exclude<KnotStrategy, "explicit">} KnotRule */
/**
 * A spline term's knots, in chart x: a numeric spline's own values, an
 * ordered term's display positions (smooth level ``i`` at ``i``). The fields
 * after ``reason`` are null, and the flags false, where the term has no knots
 * to adjust.
 * @typedef {Object} TermKnots
 * @property {boolean} available whether the Knots tool works on the term
 * @property {string|null} reason why it does not, for the tool's popover
 * @property {number[]|null} positions the interior knots in force, ascending
 * @property {number|null} count the count a rule was asked for, or the number
 *   of stated knots; can exceed ``positions``, which leave out a knot on an end
 * @property {KnotStrategy|null} strategy
 * @property {number|null} alpha the tempered quantiles' power
 * @property {boolean} from_editor the knots in force were set in the editor
 * @property {number|null} lo knots lie strictly between ``lo`` and ``hi``
 * @property {number|null} hi
 * @property {number|null} min_gap an ordered term's least distance between two
 *   knots, and between a knot and ``lo`` or ``hi``: a tenth of a level, also
 *   its grid. Null on a numeric term, where a knot a change places keeps two
 *   significant figures of the space between the knots or ends beside it
 *   (``knotGrid``); the knots it keeps stay as close as they are
 * @property {number|null} max_count the most knots the term takes; null for no limit
 * @property {boolean} resettable the knots in force or waiting differ from the
 *   original model's
 * @property {string|null} even_only why the term takes evenly spaced knots
 *   only (a natural spline, or a P-spline whose penalty order exceeds its
 *   degree), as Python refuses uneven ones; null where any spacing goes
 * @property {KnotBasis|null} [basis] how the browser rebuilds the term's
 *   B-spline basis to draw it; null for a cardinal spline, which has none
 * @property {KnotBasis|null} [waiting_basis] how it rebuilds the basis the
 *   term's waiting changes put in force, such as another kind's, while that is
 *   built differently from the one in force; null otherwise
 * @property {string|null} [difference_penalty] a P-spline's smoothing penalty
 *   in force: "standard" on evenly spaced knots, "general" (Li and Cao's) on
 *   uneven ones, "projected" (the standard one with the polynomials of degree
 *   below m left unpenalised) on knots too uneven for the general one; each
 *   order's, as "m=2 general, m=3 projected", when they differ; null for
 *   other kinds
 * @property {BasisKind|null} [kind] the spline's kind in force
 * @property {boolean|null} [select] whether shrinkage (``select=True``) is on
 * @property {BasisKind[]} [kinds] the kinds the term can be switched to
 * @property {boolean} [select_available] whether Shrink can be turned on or
 *   off on the term as its waiting changes leave it
 * @property {string|null} [select_reason] why it cannot, for its popover
 */
/**
 * A spline's kind: P-spline, B-spline, cubic regression, natural, or the
 * cardinal cubic regression spline, which code can declare and the editor
 * shows but does not offer.
 * @typedef {"ps"|"bs"|"cr"|"ns"|"cr_cardinal"} BasisKind
 */
/**
 * The basis a term's waiting changes put in force, while it differs from the
 * one in force.
 * @typedef {Object} PendingBasis
 * @property {BasisKind} kind
 * @property {boolean} select
 */
/**
 * One basis change, as /stage takes it: another kind, or Shrink
 * turned on or off.
 * @typedef {{kind:Exclude<BasisKind, "cr_cardinal">}|{select:boolean}} BasisParams
 */
/**
 * A spline basis's construction: its ``degree``; its ``ends``, "open" for a
 * P-spline or B-spline (the boundary widened by 0.001 of its range, the knots
 * carried on past it at the end spacings) or "clamped" for a cubic regression
 * or natural spline (each end repeated ``degree + 1`` times); the fitted
 * ``boundary`` in chart x; and an ordered term's ``level_values``, its smooth
 * levels on the spline's own axis, through which chart x maps to it (null on
 * a numeric term).
 * @typedef {Object} KnotBasis
 * @property {number} degree
 * @property {"open"|"clamped"} ends
 * @property {[number, number]} boundary
 * @property {number[]|null} level_values
 */
/**
 * The knots a waiting change leaves on a term, in chart x, ascending.
 * @typedef {Object} PendingKnots
 * @property {number[]} positions
 * @property {number} count as `TermKnots.count` (can exceed `positions`)
 * @property {KnotStrategy} strategy
 * @property {number|null} alpha
 * @property {boolean} from_editor the knots it leaves were set in the editor, as
 *   `TermKnots.from_editor` reads them after a Refit
 */
/**
 * One knot change, as /stage takes it: a count placed by a rule
 * (``alpha`` with tempered quantiles only), positions placed by hand in chart
 * x, or back to the knots the original model declares.
 * @typedef {{count:number, strategy:KnotRule, alpha?:number}
 *   |{positions:number[]}
 *   |{reset:true}} KnotParams
 */
/**
 * The /stage request: one structural change, with its parameters by label as
 * the session stores them. Collapse and ungroup take ``levels``. Set
 * reference takes a displayed ``level``, which may be a group label. A shape
 * takes ``lo``, ``hi``, ``degree`` and ``join``. main.js adds the Settings
 * that shape the change: ``keep_reference``, and ``level_display`` for the
 * summary.
 * @typedef {Object} StageRequest
 * @property {StagedOperation} operation
 * @property {string} term
 * @property {Record<string, unknown>} params
 * @property {boolean} [keep_reference]
 * @property {string} [level_display]
 * @property {boolean} [refit] refit every waiting change at once
 */
/**
 * A structural change waiting for Refit. The snapshot lists them oldest first.
 * @typedef {Object} PendingStep
 * @property {string} id
 * @property {StagedOperation} operation
 * @property {string} term
 * @property {string} label
 * @property {Record<string, unknown>} params
 * @property {string|null} note
 * @property {number} time Unix seconds
 * @property {string|null} [predictor] SuperLSS only: the family parameter the step acts in
 * @property {string} [predictor_label] SuperLSS only: "Mean", "CV" or "1/θ"
 * @property {string} [term_label] SuperLSS only: the bare feature name
 */
/**
 * What a term's waiting changes make of it at the next Refit: its groups by
 * label with their member levels, its shaped ranges, and its reference level.
 * @typedef {Object} TermPending
 * @property {Record<string, string[]>|null} groups
 * @property {ShapedRange[]} ranges
 * @property {string|null} reference
 * @property {string[]|null} [specials] the term's special levels once its
 *   waiting changes apply, when one of them takes levels off the curve or back
 * @property {PendingKnots|null} [knots] the term's knots once its waiting
 *   changes apply, while a knot change waits
 * @property {PendingBasis|null} [basis] the term's kind and shrinkage once its
 *   waiting changes apply, while they differ from the ones in force
 * @property {TermMarks} [marks] the term's ``marks`` once its waiting changes apply, while a
 *   change to its rules waits
 * @property {PointMark[]} [points] its jumps and kinks then
 */
/**
 * An ordered term's levels fitted free beside its curve (/free_levels): for
 * each level on the curve, its free estimate and interval as relativities on
 * the chart's scale, and the levels whose interval misses the curve.
 * @typedef {Object} FreeLevels
 * @property {string} term
 * @property {string[]} levels
 * @property {number[]} y
 * @property {number[]} lower
 * @property {number[]} upper
 * @property {string[]} flagged
 * @property {string[]} gaps the levels on the curve with no free value, where the line
 *   joining the free estimates breaks
 * @property {number} confidence the chance no interval misses a curve every level lies on
 * @property {number} [z] absent where no level is judged: a SuperLSS, or levels freed with the model
 * @property {boolean} shrunk whether a selection penalty still shrinks the free levels
 * @property {boolean} [joint] the fit freed several terms together
 * @property {boolean} [prefitted] the levels were fitted free with the model (compare_free_levels)
 * @property {number} fit_token the fit in force it was compared with; a hand edit keeps it
 * @property {string|null} notice what the comparison leaves out or could not measure, and why
 */
/**
 * The /revert_to_original request carries no fields.
 * @typedef {Record<string, never>} EmptyStructuralRequest
 */
/**
 * An ordered categorical with a spline basis, drawn as its spline: the grid
 * ``x`` (level ``i`` at ``i``), the current and fitted curves as relativities,
 * and the display indices of the smooth levels. ``available`` is false, with
 * a fixed ``reason``, while the term's handles are off; ``fits_levels`` is
 * false while the edited levels are off the spline. Null for every other term.
 * @typedef {Object} SplineView
 * @property {boolean} available
 * @property {string|null} reason
 * @property {number[]|null} x
 * @property {number[]|null} y
 * @property {number[]|null} original_y
 * @property {number[]|null} level_indices
 * @property {boolean} fits_levels
 */
/**
 * How a term's effect on the linear predictor is shown and edited, decided by the
 * fitted link: a relativity, `exp(effect)`; for an overdispersion term the
 * relativity of 1/theta, `exp(-effect)`; or on an identity or other non-log link
 * the effect itself (`additive`).
 * @typedef {Object} DisplaySpec
 * @property {'relativity'|'inverse_theta'|'additive'} kind
 * @property {string} [link] the fitted link's name, e.g. "log", "identity", "floored_log"
 */
/**
 * One smoothing penalty of a term: its strength in force, and what waits for Refit.
 * @typedef {{name:string, component:string, value:number|null, mode:'auto'|'fixed', allow_auto:boolean,
 *   pending:{mode:'auto'|'fixed', value:number|null}|null}} SmoothingComponent
 */
/**
 * @typedef {Object} TermPayload
 * @property {number[]} [weights] each point's weight; the selected share's numerator
 * @property {string} kind
 * @property {string} term_type
 * @property {number} [period] units in one turn of a closed curve
 * @property {number[]} x
 * @property {number[]} y
 * @property {number[]} original_y
 * @property {number[]|null} previous_y
 * @property {string[]|null} levels
 * @property {number} n_points
 * @property {Record<string, unknown>|null} controls
 * @property {GroupDisplayPayload|null} group_display
 * @property {ImpactPayload} impact
 * @property {number|null} [effective_df]
 * @property {SmoothingComponent[]} [smoothing]
 * @property {TermReference|null} [reference]
 * @property {TermRules|null} [rules] the term's shape rules; null when it has none
 * @property {Array<{label:string, indices:number[]}>} [level_groups]
 * @property {TermShape} shape
 * @property {TermPending|null} [pending]
 * @property {boolean} [edited] whether the term carries hand edits
 *   (Python's `EditorSession.edited_terms()`)
 * @property {SplineView|null} [spline_view]
 * @property {TermMarks} [marks] the rules and the
 *   change points the chart draws; ``held`` says whether the fit holds the curve to the rules
 *   anywhere, null where it keeps no record
 * @property {PointMark[]} [points] the jumps and kinks in the curve
 * @property {RuleTools|null} [rule_tools] null on a term that takes no rule
 * @property {ReachedSlices[]} [reached] the slices its reaching rules hold, one entry per partner
 * @property {TermUnseen|null} [unseen] the New levels choice; null except on a plain categorical
 * @property {TermKnots|null} [knots] the term's knots and the Knots tool's state
 * @property {boolean} [unsmoothed] whether the term has smoothing the Unsmoothed
 *   toggle can switch off: a spline
 * @property {DisplaySpec} [display] the unit of `y`; absent means relativity
 * @property {string} [y_label]
 * @property {string} [x_label]
 * @property {string} [title]
 * @property {string} [parameter]
 * @property {string|null} [parameter_label] null for a splice's chance above the threshold, whose
 *   piece has one parameter
 * @property {string|null} [parameter_note] short note under the parameter's heading; null for a
 *   splice's chance above the threshold, whose part heading already describes it
 * @property {string} [parameter_role]
 * @property {'widens'|'narrows'|'neither'|null} [parameter_raising] what raising the term's
 *   shown curve does to the response's spread; null where its parameter states nothing
 * @property {string} [term_label]
 * @property {Record<string, string>} [unavailable] SuperLSS and splice terms only: the reason for each term tool that is off
 * @property {SplicePiece} [piece] splice terms only: the piece the term acts in
 * @property {string} [piece_label] splice terms only: part heading with the formatted threshold, such as "Chance of passing €10,000"
 * @property {string} [piece_note] splice terms only: short part description followed by its family name, or "odds" on a logit link for the chance part
 */
/**
 * A spline term fitted with its smoothing switched off (/unsmoothed). Its line
 * is on the term's own ``x``, with relativities under the same centring as the
 * curve. ``note`` holds what to show when the refit stopped before it
 * converged or a selection penalty shrinks the line, and null otherwise;
 * ``fit_token`` is the fit in force it was fitted beside.
 * @typedef {Object} UnsmoothedLine
 * @property {string} term
 * @property {number[]} x
 * @property {number[]} y
 * @property {string|null} note
 * @property {number} fit_token
 */
/**
 * One term's Unsmoothed line in the browser, for one fit in force: its fit
 * running, the line, the sentence Python refused it with, or the failure of
 * the request itself, which turning the toggle on again retries.
 * @typedef {Object} UnsmoothedEntry
 * @property {number} fit_token
 * @property {'running'|'ready'|'refused'|'failed'} status
 * @property {UnsmoothedLine|null} line
 * @property {string|null} reason
 */
/**
 * Where a plain categorical's levels unseen at fit go: the in-force
 * ``policy`` ("error", "base" or a group label), the control's ``choices``
 * (Refuse, Reference, then one per group) and the fixed ``reason`` the choice
 * cannot be made now, else null.
 * @typedef {Object} TermUnseen
 * @property {string} policy
 * @property {Array<{value:string, label:string}>} choices
 * @property {string|null} reason
 */
/**
 * The /set_unseen request: the term and the policy chosen.
 * @typedef {Object} SetUnseenRequest
 * @property {string} term
 * @property {string} unseen
 */
/**
 * The /rating_table response: the term's main-effect block of the Excel
 * export, with the number format and the note the workbook gives it, and
 * ``available`` false with a fixed ``reason`` when there is no table.
 * @typedef {Object} RatingTableResponse
 * @property {string} term
 * @property {boolean} available
 * @property {string|null} reason
 * @property {string[]} columns
 * @property {Array<Array<string|number|boolean|null>>} rows
 * @property {Array<string|null>} formats
 * @property {string|null} note
 * @property {number} model_revision
 */
/**
 * A parameter's link as the browser inverts it: exp(eta), floor + exp(eta), eta itself, the
 * logistic 1 / (1 + exp(-eta)), or for a parameter bounded between two walls
 * lower + (upper - lower) / (1 + exp(-eta)). An "other" link is not inverted in the browser.
 * @typedef {{kind:"log"} | {kind:"floored_log", floor:number} |
 *   {kind:"bounded_logit", lower:number, upper:number} | {kind:"identity"} | {kind:"logit"} |
 *   {kind:"other"}} DistributionLink
 */
/**
 * @typedef {Object} DistributionParameter
 * @property {string} name the model's parameter name
 * @property {string} label
 * @property {"average"|"spread"|"shape"} role
 * @property {DistributionLink} link
 * @property {DisplaySpec} [display] how its terms are shown: a relativity, the relativity of
 *   1/theta, or an added amount; a relativity where absent
 * @property {string} [value_label] what the Explain tab's walk gives the value of; the label
 *   where absent
 * @property {string|null} [description] one sentence saying what the parameter is
 */
/**
 * Link-scale predictors, one row per panel row or fan column, in `parameters` order.
 * @typedef {{rows:number[][], columns:number[][]}} DistributionEta
 */
/**
 * The panel's amount axis: log10 of the amount, with `min` and `max` in decades, or the amount
 * itself on "linear". `clipped_below` says the cap on decades raised the lower end.
 * @typedef {{scale:"log10"|"linear", min:number, max:number, clipped_below:boolean}} DistributionAxis
 */
/**
 * One law as a table (editor/lss/laws.py): knots `u` in logit p' and `t`, the axis coordinate of
 * the quantile, with the slopes dT/du; `error` is the largest checked error and `unchecked` the
 * intervals that could not be checked. A mean is a number, "infinite" or null where unknown.
 * @typedef {Object} DistributionLawTable
 * @property {number} zero
 * @property {number} [one] probability of exactly 1, for a share with a mass at 1
 * @property {number|"infinite"|null} mean
 * @property {number[]} u
 * @property {number[]} t
 * @property {number[]} slope
 * @property {number} error
 * @property {number} unchecked
 */
/** @typedef {{rows:DistributionLawTable[], columns:DistributionLawTable[]}} DistributionLawSet */
/**
 * The /distribution response (SuperLSS sessions only): one feature's rows and
 * fan columns with every other feature at the reference row, each with the
 * fitted and the edited model's predictors. `kind` "empty" draws only
 * `empty_reason`; its `amount_axis` is null. A reply overtaken by a newer
 * model revision is `{status:"superseded", model_revision}` instead.
 * @typedef {Object} DistributionPanelResponse
 * @property {string} feature
 * @property {"lognormal_mean"|"gamma"|"tweedie"|"negative_binomial"|null} family the browser
 *   maths that draws it from `eta`; null where it has none, and the panel draws `laws`
 * @property {"numeric"|"levels"|"empty"} kind
 * @property {string|null} empty_reason
 * @property {Array<{label:string, x:number|null, level:string|null}>} rows
 * @property {Array<{x:number|null, level:string|null}>} columns
 * @property {DistributionParameter[]} parameters
 * @property {Record<string, string>} term_keys each parameter's term for this feature
 * @property {{fitted:DistributionEta, edited:DistributionEta}} eta
 * @property {DistributionAxis|null} amount_axis
 * @property {{fitted:DistributionLawSet, edited:DistributionLawSet|null}|null} laws each row's and
 *   fan column's law where `family` is null: the fitted model's, and the edited one's where an
 *   edit moved them; null for the browser's own maths
 * @property {string|null} accuracy_note what to make of readouts the tables could not hold to
 *   the printed precision
 * @property {string|null} amount_unit
 * @property {Array<{column:string, value:unknown}>} reference the other features' values
 * @property {string|null} cap_note
 */
/**
 * One feature a risk takes a value of (/risk): a numeric column with its training range, or a
 * column of levels. `reference` is the reference row's value, and `terms` names, per family
 * parameter, the term that reads the column.
 * @typedef {Object} RiskFeature
 * @property {string} column
 * @property {"numeric"|"levels"} kind
 * @property {number|null} min
 * @property {number|null} max
 * @property {number|string} reference
 * @property {string[]|null} levels
 * @property {Record<string, string>} terms
 * @property {string|null} [note] a splice's column of levels: the sentence naming the levels
 *   left out of `levels`, those some piece fitted no rows at; null when none is
 */
/**
 * A risk: a value for each feature it names, a number or a level's label. A feature it leaves
 * out sits at the reference row's value.
 * @typedef {Record<string, number|string>} RiskValues
 */
/** @typedef {"a"|"b"|"c"|"d"|"e"|"f"|"g"|"h"} RiskId a risk's letter, which it keeps while it is held */
/**
 * Explain-tab rows in display order, the selected row, and the walk's starting point.
 * @typedef {{risks:Array<{id:RiskId, values:RiskValues}>, selected:RiskId,
 *   start:"reference"|"first"}} RiskProfiles
 */
/**
 * A law's mean and spread (editor/lss/laws.py `law_moments`): each a number, "infinite", or null
 * where the family does not give it or float64 cannot tell it. The spread is the CV on a log10
 * axis and the standard deviation on a linear one, or with no axis.
 * @typedef {{mean:number|"infinite"|null, spread:number|"infinite"|null}} RiskMoments
 */
/**
 * A count law as a table: P(Y = k) and P(Y >= k) for k from 0 to COUNT_REACH; both empty where
 * the row could not be tabulated.
 * @typedef {{pmf:number[], sf:number[]}} RiskCountTable
 */
/**
 * Counts in groups (editor/lss/laws.py `count_groups`): group i holds the counts from edges[i] to
 * edges[i + 1] - 1. `fitted[r]` is risks[r]'s chance of each group under the opened model, and
 * `edited[r]` under the edited one; `edited` is null where nothing is edited.
 * @typedef {{edges:number[], fitted:number[][], edited:number[][]|null}} RiskCountGroups
 */
/**
 * One parameter's steps along a walk (`editor/explain.py`): `amounts` at start and after each
 * step, link-scale `moves`, display `effects` (`null` where unused or non-finite), `settled`,
 * and `held` reason (or `""`).
 * @typedef {{start:number, amounts:Array<number|null>, moves:Array<number|null>,
 *   effects:Array<number|null>, settled:boolean[], held:string[]}} RiskWalkPart
 */
/**
 * Steps to a row (`column` is `null` for a pair) under the opened (`fitted`) and in-force models.
 * @typedef {{steps:Array<{label:string, column:string|null}>, fitted:RiskWalkPart[],
 *   edited:RiskWalkPart[]}} RiskWalk
 */
/**
 * Walks from the reference row and from the first row (`null` for the first row itself).
 * @template {RiskWalk} [W=RiskWalk]
 * @typedef {{reference:W, first:W|null}} RiskWalks
 */
/**
 * One risk of a /risk reply.
 * @typedef {Object} RiskRow
 * @property {RiskId} [id] the letter the browser asked under, which it puts on the reply
 * @property {RiskValues} values
 * @property {{fitted:number[], edited:number[]}} eta
 * @property {{fitted:number[]|null, edited:number[]|null}} natural  in `parameters` order, null
 *   where the model's parameters cannot be formed, as `moments` is
 * @property {{fitted:RiskMoments|null, edited:RiskMoments|null}} moments
 * @property {RiskWalks} walks
 * @property {{fitted:DistributionLawTable|RiskCountTable|null,
 *   edited:DistributionLawTable|RiskCountTable|null}|null} law where `family` is null, the
 *   risk's law as a table, of its amounts on a "risk" reply and of its counts on a "counts" one:
 *   the opened model's, and the edited one's where an edit moved the model (null where the
 *   parameters cannot be formed); null for the browser's own maths
 */
/**
 * The /risk response (SuperLSS sessions only): each risk asked for, completed with the reference
 * row's values, and its link-scale predictors under the opened and the edited model, in
 * `parameters` order and with every offset at zero. Every `fitted` field in this reply comes from
 * the model the editor was opened with, not the latest Refit, and is labelled "original". `kind`
 * is "counts" for a family of counts, which has no amount axis, and "unavailable", with its
 * `reason`, where the family has no distribution function. A family the browser has maths for is
 * named in `family`; for every other, `family` is null and each risk carries its `law`.
 * A reply overtaken by a newer model revision is `{status:"superseded", model_revision}` instead.
 * @typedef {Object} RiskResponse
 * @property {"lognormal_mean"|"gamma"|"tweedie"|"negative_binomial"|null} family
 * @property {DistributionParameter[]} parameters
 * @property {string|null} amount_unit
 * @property {"risk"|"counts"|"unavailable"} kind
 * @property {string|null} [reason] why an "unavailable" reply draws no distribution
 * @property {boolean} atom the law has a chance of exactly zero, which the table reads
 * @property {RiskFeature[]} features
 * @property {RiskRow[]} risks
 * @property {DistributionAxis|null} amount_axis
 * @property {RiskCountGroups|null} [count_groups] for counts too high for a bar each
 * @property {string|null} accuracy_note what to make of readouts the tables could not hold to
 *   the printed precision
 */
/**
 * A waterfall walk with its link-scale axis bounds and round display marks.
 * @typedef {RiskWalk & {axis:{low:number, high:number, marks:Array<{at:number, text:string}>}}} RiskAxisWalk
 */
/**
 * SuperGLM `/risk` response: per-row waterfall walks and 95% mean intervals (`null` if undetermined).
 * @typedef {Object} MeanRiskResponse
 * @property {"mean"} kind
 * @property {[{name:string, label:string, role:"average", display:DisplaySpec, rule:string}]} parameters
 * @property {null} amount_unit
 * @property {RiskFeature[]} features
 * @property {Array<{id?:RiskId, values:RiskValues, walks:RiskWalks<RiskAxisWalk>,
 *   range:{fitted:[number, number]|null, edited:[number, number]|null}}>} risks
 */
/**
 * One model's answer to a check. An unavailable body carries only the first five fields, with
 * `reason` saying why; an available one adds the check's own statistics.
 * @typedef {{available:boolean, reason:string|null, flagged:boolean, outside:number, cells:number}
 *   & Record<string, unknown>} CheckBody
 */
/**
 * A check's /report payload: the model in force (`edited`) and, when it differs from the fit,
 * the fitted model (`original`), both on `split`, which is null for a session with no rows to read.
 * A request the check lane gave away to another check while its model is still in force is
 * answered `{status:"displaced", model_revision, request_sequence, in_force}`, which the page asks
 * again (state/actions.js).
 * @typedef {Object} CheckPayload
 * @property {GraphKind|FacetKind} report
 * @property {boolean} available
 * @property {string|null} reason
 * @property {boolean} compares_edit
 * @property {{name:string, label:string, n_obs:number, rows_id:number, left_out?:string|null}|null} split
 *   `rows_id` names its rows, which another set under the same name and size does not share;
 *   `left_out` is a splice's sentence for the counted rows it left out, which some piece cannot read
 * @property {{edited:CheckBody, original:CheckBody|null}} models
 * @property {number} [model_revision]
 * @property {number|null} [request_sequence]
 * @property {string|null} [in_force]
 */
/**
 * One panel of Residuals by input: the predicted Mean's bins (`role` "prediction") or an input's
 * ("input", as an input may be named "predicted Mean" too), by `edges` (a number) or `levels`,
 * with each bin's rows and moments, each moment's null band, and the bins outside it. A band edge
 * is null where the bin has too few rows to have one.
 * @typedef {{role:'prediction'|'input', name:string, edges?:number[]|null, levels?:string[]|null, n:number[],
 *   mean:Array<number|null>, sd:Array<number|null>, skew:Array<number|null>,
 *   mean_half:Array<number|null>, sd_lower:Array<number|null>, sd_upper:Array<number|null>,
 *   skew_half:Array<number|null>, outside:{mean:number[], sd:number[], skew:number[]}}} ResidualPanel
 */
/** @typedef {'mean'|'sd'|'skew'} ResidualMoment */
/**
 * Residuals by input's body: its panels, the predicted Mean first; `worst` is the moment with
 * the most bins outside.
 * @typedef {{panels:ResidualPanel[], worst:ResidualMoment|null}} ResidualsStats
 */
/**
 * Residual map's body: the two inputs, each axis by `edges` or `levels`, each level's identity in
 * `keys` (levels such as 1 and "1" print alike), and per cell, indexed [across][up], its rows,
 * mean residual and z = mean · √rows (null in an empty cell); the band on |z|, and the cells
 * outside it as [across, up] (`outside` counts them).
 * @typedef {{inputs:[string, string], x_edges?:number[]|null, x_levels?:string[]|null,
 *   x_keys?:string[]|null, y_edges?:number[]|null, y_levels?:string[]|null, y_keys?:string[]|null,
 *   count:number[][], mean:Array<Array<number|null>>, z:Array<Array<number|null>>, z_band:number|null, outside_cells:Array<[number, number]>}} ResidualMapStats
 */
/**
 * One panel of a worm plot: a group's label, its identity (`key`: its level's type and text, or
 * its label), its rows, its points (thinned), and its detrended band at each point.
 * @typedef {{label:string, key:string, n:number, z:number[], deviation:number[], band_lower:Array<number|null>,
 *   band_upper:Array<number|null>, outside:number}} WormPanel
 */
/**
 * A group's Q-statistics (Royston and Wright 2000): each moment's score under its null. A worm
 * body holds a row per panel, in order, then the overall row. A score is null where its moment
 * is not read, or where it is infinite, which `extreme` names as low or high: a variance of zero's
 * is -inf, and so is a kurtosis's past Anscombe and Glynn's pole.
 * @typedef {{group:string, n:number, mean_z:number|null, variance_z:number|null,
 *   skewness_z:number|null, kurtosis_z:number|null,
 *   extreme:Partial<Record<'mean_z'|'variance_z'|'skewness_z'|'kurtosis_z', 'low'|'high'>>,
 *   flagged:boolean}} QStatisticsRow
 */
/**
 * Worm plot's body: its input, a panel per group, the Q-statistics and their band on |z|.
 * @typedef {{input:string, panels:WormPanel[], q_statistics:QStatisticsRow[], q_band:number|null}} WormStats
 */
/**
 * A staircase as the library sends it (`MeanReliability.to_json()`, its notes emptied): per step,
 * in increasing prediction, its predictions' range, height (`recalibrated`), weight, rows, sum of
 * w·y and of w·x, whether it holds no event (`zero`), its band and whether it left it; then the
 * score's parts (`mean_score = mcb - dsc + unc`), the luck line of MCB and its p, R*, the Pearson
 * dispersion (a count's against its own law, from the editor), the steps outside, the rows and the
 * redraws. A value with no finite number is null.
 * @typedef {{blocks:{x_lo:Array<number|null>, x_hi:Array<number|null>, recalibrated:Array<number|null>,
 *   weight:Array<number|null>, rows:Array<number|null>, actual:Array<number|null>, expected:Array<number|null>,
 *   zero:boolean[], lower:Array<number|null>|null, upper:Array<number|null>|null, flagged:boolean[]|null},
 *   band_level:number, band_source:string, score:string, mean_score:number|null, mcb:number|null,
 *   dsc:number|null, unc:number|null, r_star:number|null, mcb_luck:number|null, mcb_p:number|null,
 *   unit:string, weight_reading:string, pearson_dispersion:number|null, outside:number|null,
 *   n_rows:number, n_redraws:number, seed:number}} ReliabilityJSON
 */
/**
 * The weight strip under a staircase: `MEAN_STRIP_BINS` bins of weight by prediction, on the
 * staircase's axis (`log` when it is logarithmic), `edges` one longer than `weight`.
 * @typedef {{edges:number[], weight:number[], log:boolean}} WeightStrip
 */
/**
 * Mean reliability's body: the staircase, its strip, the outcome's kind with the thresholds the
 * picker suggests for Exceedance reliability, the score's name and unit, the band's source and
 * the editor's own sentences.
 * @typedef {{reliability:ReliabilityJSON, strip:WeightStrip|null,
 *   response:{kind:ResponseKind, suggested:number[]}, score_label:string, unit_label:string,
 *   level_source?:string, n_draws?:number, level_note?:string|null, notes:string[]}} MeanStats
 */
/**
 * Exceedance reliability's body: the staircase of the event "at least `threshold`", read under the
 * Brier score, `event_label` naming it ("at least 25,000").
 * @typedef {{reliability:ReliabilityJSON, strip:WeightStrip|null, threshold:number, event_label:string,
 *   score_label:string, unit_label:string, level_source?:string, n_draws?:number,
 *   level_note?:string|null, notes:string[]}} ExceedanceStats
 */
/**
 * A Murphy diagram as the library sends it: each model's mean elementary score at each cut-off
 * (`a` the edit, `b` the fit), `difference = a - b` (below zero the edit scores better there), its
 * pointwise SE and the sup-t critical value of the band for every cut-off at once.
 * @typedef {{level:number, n_observations:number, thresholds:Array<number|null>, a:Array<number|null>,
 *   b:Array<number|null>, difference:Array<number|null>, difference_se:Array<number|null>,
 *   functional:'mean'|'quantile', sup_t:number|null, unit:string}} MurphyJSON
 */
/**
 * One score of the power sweep: its name, and the edit's difference from the fit under it.
 * @typedef {{power:number, score:string, mean_diff:number|null, se:number|null, t:number|null,
 *   defined:boolean, heavy_tail:boolean, note:string|null}} SweepEntry
 */
/**
 * One group of "Split the gap by": its label, rows, weight, and the difference with its SE and t.
 * @typedef {{label:string, n:number, weight:number|null, mean_diff:number|null, se:number|null,
 *   t:number|null}} GapSegment
 */
/**
 * Edit against fit's body: the score and the overall difference, edit minus fit (below zero these
 * rows prefer the edit); the power sweep; the mean diagram (null with `mean_reason` for a family
 * that predicts a median, where the headline score is the 50% quantile score); the quantile
 * diagram at each level with its total and, under a split, its own table of groups, or null with
 * its reason; the split, or null; and whether the rows are the fitted ones.
 * @typedef {{fitted_rows:boolean, score:string, score_label:string, unit_label:string,
 *   overall:{mean_diff:number|null, se:number|null, t:number|null, n:number},
 *   power_sweep:SweepEntry[]|null, mean:MurphyJSON|null, mean_reason?:string|null,
 *   quantile:{levels:number[], curves:Record<string, MurphyJSON & {total?:{mean_diff:number|null,
 *     se:number|null, t:number|null, n:number}, segments?:GapSegment[]}>}|null, quantile_reason:string|null,
 *   by:{column:string, kind:'levels'|'number', segments:GapSegment[]}|null, notes:string[],
 *   threshold_mode?:{available:boolean, reason:string|null}}} CompareStats
 */
/**
 * CRPS by threshold as the library sends it (`ThresholdScores.to_json()`, its notes emptied): the
 * thresholds `z` (whole numbers when `lattice`), each model's mean Brier score of "at most z"
 * (`a` the model in force or the edit, `b` the fit), their difference `a - b` with its pointwise
 * SE and the sup-t value of the band for every threshold at once; decomposed, the shared UNC and
 * each model's MCB, DSC and luck line, the most MCB a right model reaches by chance for the whole
 * curve at once. `totals` holds per model `crps`, `area`, `gap` and, decomposed, `mcb`, `dsc`,
 * `unc`, `mcb_luck`, `mcb_p`, `mcb_on_thresholds` and `outside`. A value with no finite number is
 * null.
 * @typedef {{kind:string, z:Array<number|null>, brier_a:Array<number|null>, brier_b:Array<number|null>|null,
 *   difference:Array<number|null>|null, difference_se:Array<number|null>|null, sup_t:number|null,
 *   unc:Array<number|null>|null, mcb_a:Array<number|null>|null, dsc_a:Array<number|null>|null,
 *   luck_a:Array<number|null>|null, mcb_b?:Array<number|null>|null, dsc_b?:Array<number|null>|null,
 *   luck_b?:Array<number|null>|null, totals:Record<string, Record<string, number|string|null>>,
 *   n_rows:number, weight_reading:string, lattice:boolean, n_redraws:number|null, alpha:number,
 *   seed:number, notes:string[]}} ThresholdScoresJSON
 */
/**
 * Calibration by threshold's body: the model in force's scores, decomposed, with its luck line;
 * where the luck line's redraws came from (`level_source` "known" or "simulated") and how many,
 * the sentence when it fell back, the unit, the outcome's kind, for counts the largest count
 * observed where the body gives it, and the editor's own sentences.
 * `threshold_mark` is the value the view marks on its threshold axis: a splice's threshold, null
 * for any other model.
 * @typedef {{scores:ThresholdScoresJSON, level_source?:string, n_draws?:number, level_note?:string|null,
 *   unit_label:string, kind:ResponseKind, largest_count?:number|null, notes:string[],
 *   above_luck?:ThresholdsAboveLuck|null, threshold_mark?:number|null}} ThresholdCalibrationStats
 */
/**
 * Where Calibration by threshold's MCB is above its luck line: the lowest and highest threshold
 * above it, the stretches of neighbouring thresholds they make, and the share of the split's rows,
 * each counted by its frequency weight, whose outcome lies from the lowest to the highest.
 * @typedef {{low:number, high:number, stretches:number, share:number}} ThresholdsAboveLuck
 */
/**
 * Edit against fit's By threshold body: the edit's (`a`) and the fit's (`b`) scores, their CRPS
 * difference overall (edit minus fit, below zero these rows prefer the edit) and by the split's
 * groups, whether the rows are the fitted ones, for counts the largest count observed where the
 * body gives it, the editor's sentences, and the value it marks on its threshold axis
 * (`threshold_mark`, a splice's threshold).
 * @typedef {{fitted_rows:boolean, scores:ThresholdScoresJSON, largest_count?:number|null,
 *   overall:{mean_diff:number|null, se:number|null, t:number|null, n:number},
 *   by:{column:string, kind:'levels'|'number', segments:GapSegment[]}|null, notes:string[],
 *   threshold_mark?:number|null}} ThresholdCompareStats
 */
/**
 * What Undo and Redo would take next, edits and structural steps alike; null
 * when there is nothing.
 * @typedef {Object} UndoRedo
 * @property {string|null} undo
 * @property {string|null} redo
 */
/**
 * A SuperLSS family's parameter beside its average: its name, its label, and what raising its
 * shown curve does to the response's spread (null where its family states nothing).
 * @typedef {{parameter: string, label: string, raising: 'widens'|'narrows'|'neither'|null}} SpreadParameter
 */
/** @typedef {"body"|"exceedance"|"tail"} SplicePiece a splice's piece */
/** @typedef {"split"|"layer"} SpliceMethod how a splice's chance above the threshold is fitted */
/**
 * The link of a split splice's chance above the threshold, as the browser inverts it: any link
 * a binomial SuperGLM fits under, the type `exceedanceChance` reads (distribution/splice.js).
 * @typedef {import("../distribution/splice.js").BinomialLink} SpliceExceedanceLink
 */
/**
 * A splice's tail shape at the threshold, read from the fitted tail, with its band. `varies`
 * names the columns a declared shape term reads; it is empty when the shape is one value. Both
 * ends of the band are null where `limit` says no band is given.
 * @typedef {Object} SpliceTailShape
 * @property {number|null} value
 * @property {number|null} lower
 * @property {number|null} upper
 * @property {number} level the band's level, 0.95
 * @property {string[]} varies
 * @property {string|null} [scope] for a varying shape read over only the rows at levels the
 *   tail was fitted on, the card's note saying so; null otherwise
 * @property {string|null} [limit] where the tail's fit left the shape at a limit of its range, on
 *   every row or some, the sentence saying so; null otherwise
 */
/**
 * What a splice session's editor state says of the whole splice (`EditorSnapshot.splice`).
 * The shares are count-weighted over the training rows: `observed_share` the data's,
 * `fitted_share` the opened fit's, its chance above the threshold coming from `share_source`.
 * @typedef {Object} SpliceState
 * @property {number} threshold
 * @property {SpliceMethod} method
 * @property {string|null} unit the amount's unit, shown beside the threshold when set
 * @property {number} observed_share
 * @property {number} fitted_share
 * @property {"exceedance"|"body"} share_source
 * @property {Array<{piece:SplicePiece, label:string, note:string}>} pieces in order
 * @property {SpliceTailShape} tail_shape
 */
/**
 * The /summary answer for a splice session. `in_force_share` is the edited splice's share
 * above the threshold, `fitted_share` the opened fit's; the card and the Summary tab both
 * read it. `header` is the Summary tab header line (for example "Splice · Gamma up to €10,000 · generalised Pareto above · split").
 * @typedef {Object} SpliceSummaryPayload
 * @property {"splice"} kind
 * @property {boolean} available
 * @property {string} [error]
 * @property {string} header
 * @property {number} threshold
 * @property {string|null} unit
 * @property {number} rows training rows with a positive count
 * @property {number} observed_share
 * @property {number} fitted_share
 * @property {number} in_force_share
 * @property {"exceedance"|"body"} share_source
 * @property {Array<{piece:SplicePiece, label:string, rows:number, converged:boolean,
 *   terms:string}>} pieces
 * @property {SpliceTailShape} tail_shape
 * @property {"in_force"|"original"|"refit"} source the model the tab was asked of
 * @property {number} model_revision
 * @property {number|null} [request_sequence] the request's sequence, null when it sent none
 * @property {string} [in_force]
 */
/**
 * A risk's link-scale predictors per splice piece: the body's in its parameters' order, the
 * tail's scale and shape, and the chance above's, null in the layer method.
 * @typedef {{body:number[], tail:number[], exceedance:number|null}} SplicePredictors
 */
/**
 * The /risk answer for a splice session: drawn (`kind` "splice"), or not drawn
 * (`kind` "unavailable", with its `reason`), for a body or links the page has no maths for.
 * @typedef {SpliceRiskDrawn|SpliceRiskUnavailable} SpliceRiskResponse
 */
/**
 * A splice's one-risk view as drawn. Every offset is at zero. `layer_check` is observed against
 * expected inside the layer the request named, over the default split's rows every piece can
 * read, `left_out` saying how many it left out; null when no layer was asked. A split it cannot
 * read has its `reason` and null figures.
 * @typedef {Object} SpliceRiskDrawn
 * @property {"splice"} kind
 * @property {null} reason
 * @property {RiskFeature[]} features
 * @property {{fitted:SplicePredictors, edited:SplicePredictors}} reference
 * @property {Array<{id?:RiskId, values:RiskValues, pieces:{fitted:SplicePredictors,
 *   edited:SplicePredictors}}>} risks
 * @property {{threshold:number, method:SpliceMethod, body_family:"gamma"|"lognormal_mean",
 *   body_links:DistributionLink[], tail_links:DistributionLink[],
 *   exceedance_link:SpliceExceedanceLink|null}} splice
 * @property {DistributionAxis|null} amount_axis
 * @property {string|null} amount_unit
 * @property {{split:string, label:string, attachment:number, end:number, observed:number|null,
 *   expected:number|null, rows_reaching:number|null, reason?:string|null,
 *   left_out?:string|null}|null} layer_check
 */
/**
 * A splice's one-risk view the page cannot draw: the sentence that says so, with every risk's
 * predictors and the splice's facts, `body_family` null where the page has no maths for the
 * body. No axis and no layer check.
 * @typedef {Omit<SpliceRiskDrawn, "kind"|"reason"|"splice"|"amount_axis"|"layer_check"> & {
 *   kind: "unavailable", reason: string, amount_axis: null, layer_check: null,
 *   splice: Omit<SpliceRiskDrawn["splice"], "body_family"> & {
 *     body_family: SpliceRiskDrawn["splice"]["body_family"]|null}}} SpliceRiskUnavailable
 */
/**
 * The /distribution answer for a splice term: the SuperLSS panel's, with each row's and
 * column's per-piece predictors in place of `eta`, and `slot` naming the predictor the dragged
 * term moves, for the drag preview. `sweep` says how the term's column is swept, as a SuperLSS
 * panel's `kind` does, null where nothing is drawn; `splice` holds the facts each row's law is
 * built from, as Explain's.
 * @typedef {Omit<DistributionPanelResponse, "eta"|"family"|"kind"|"laws"|"accuracy_note"> & {
 *   kind: "splice"|"unavailable",
 *   sweep: "numeric"|"levels"|null,
 *   splice: SpliceRiskResponse["splice"],
 *   pieces:{fitted:{rows:SplicePredictors[], columns:SplicePredictors[]},
 *     edited:{rows:SplicePredictors[], columns:SplicePredictors[]}},
 *   slot:{piece:SplicePiece, index:number}}} SplicePanelResponse
 */
/**
 * @typedef {Object} EditorSnapshot
 * @property {number} model_revision
 * @property {string} [in_force] names the model in force: two snapshots hold one model exactly
 *   when their tokens are equal, so an undo gives back the token its edit replaced
 * @property {number} [state_generation]
 * @property {number} [chart_generation]
 * @property {Record<string, string>} [term_versions] each term's version, by which the
 *   API client completes a reply that leaves out the terms it already holds
 * @property {string} selected_term
 * @property {Record<string, TermPayload>} terms
 * @property {Record<string, InteractionView>} [interactions] each interaction, drawn beside the
 *   terms and never edited, keyed as the model keys it
 * @property {Record<string, string>} [interaction_versions] each interaction's version, as
 *   `term_versions` names each term's
 * @property {Record<string, number[]>} selection
 * @property {UndoRedo} undo_redo
 * @property {TimelineEntry[]} timeline
 * @property {boolean} in_force_is_original
 * @property {string|null} [notice] what the session could not carry over when the model's
 *   fit was replaced in place, for the alert; sent once
 * @property {PendingStep[]} [pending]
 * @property {Record<string, string|null>} [exports_off] why Export does not offer the Final fit model or
 *   the model report; null where offered
 * @property {JobStatus[]} [jobs_running] jobs still running when this state was read
 * @property {number} [results_generation] counts the Run CV and Final fit jobs that ended, done,
 *   failed or cancelled: it moves when a job ends
 * @property {number} [fit_token] changes only when the fitted model in force is replaced
 * @property {Record<string, string>} [unavailable] SuperLSS and splice sessions only: the reason for each session
 *   tool that is off; a splice's `structural` says why no change that refits is offered
 * @property {SpreadParameter[]} [spread_parameters] SuperLSS sessions only: the family's parameters
 *   beside its average, whether or not a term shows them
 * @property {GraphKind[]} [checks] the checks the model's family supports, those of inputs
 *   included; none for a SuperGLM
 * @property {CheckInput[]} [check_inputs] the inputs a check of inputs can read, in term order
 * @property {ResponseKind} [response_kind] SuperLSS sessions only: the family's outcome
 * @property {CheckInput[]} [split_columns] the columns of the default split's rows, by kind, which
 *   Edit against fit's "Split the gap by" lists
 * @property {SpliceState} [splice] splice sessions only: the threshold, the shares above it, the
 *   pieces and the tail shape
 */
/**
 * @typedef {Object} StructuralTransitionTiming
 * @property {string} operation
 * @property {number} fit_ms
 * @property {number} summary_ms
 * @property {number} state_ms
 * @property {number} server_total_ms
 */
/**
 * @typedef {Object} StructuralTransitionEnvelope
 * @property {EditorSnapshot} state
 * @property {SummaryPayload} summary
 * @property {StructuralTransitionTiming} timing
 */
/**
 * @typedef {Object} MutationDescriptor
 * @property {string} name
 * @property {string} path
 * @property {Record<string, unknown>} payload
 */
/**
 * ``blocking`` is false for a change that fits nothing, such as a stage, and for Refit, which
 * runs in the background: no busy overlay, and nothing goes inert.
 * @typedef {MutationDescriptor & {
 *   blocking?:boolean,
 *   onRequestSettled?:()=>void|Promise<void>,
 *   onPrimaryCommitted?:()=>void|Promise<void>,
 *   onPaintSettled?:()=>void|Promise<void>
 * }} StructuralMutationDescriptor
 */
/**
 * @typedef {Object} EvidenceState
 * @property {EvidenceStatus} status
 * @property {number|null} revision
 * @property {string|null} inForce the model (`in_force`) the newest request asked about, or the
 *   payload describes once it lands
 * @property {number} sequence
 * @property {unknown} payload
 * @property {string|null} error
 * @property {{path:string, payload:Record<string, unknown>}|null} retry
 */
/**
 * @typedef {{kind:"term"|"interaction", name:string}} FeatureView what the chart shows
 *   (state/feature_view.js)
 */
/**
 * @typedef {Object} InteractionView an interaction's own curves, one per band of its second
 *   input, and the gap of each band against the reference band (`editor/interaction_view.py`)
 * @property {string} title
 * @property {string} kind
 * @property {number[]} x
 * @property {string[]|null} levels the first input's levels, where `x` is their positions
 * @property {string} x_label
 * @property {string} y_label
 * @property {(string|number)[]} bands a number's slices are numbers
 * @property {string} band_label
 * @property {string|number} reference
 * @property {number[][]} series the interaction alone, one row per band, on the display scale
 * @property {(number[]|null)[]} gap each band against the reference, null at the reference
 * @property {{text:string, fit:boolean, kept:boolean}|null} rules
 * @property {DisplaySpec} display
 * @property {string} [parameter]
 * @property {string} [parameter_label]
 * @property {"average"|"spread"} [parameter_role]
 */
/**
 * @typedef {{partner:string, bands:(string|number)[], series:number[][]}} ReachedSlices
 *   the slices across all interactions with one partner, on the term's display
 */
/**
 * @typedef {Object} EditorViewState
 * @property {FeatureView} feature
 * @property {AppView} activeView the view on screen; 'assess' is the Assess tab's overview
 * @property {EditorMode} mode
 * @property {TermView} termView
 * @property {boolean} showCi
 * @property {boolean} showContrib
 * @property {FreeLevels|null} freeLevels the last free-level comparison, drawn
 *   while it is shown and its term and the fit in force are the ones in view
 * @property {boolean} showFreeLevels Free levels is on; turned off, the comparison
 *   is kept, so turning it on again for the same term and fit draws it at once
 * @property {boolean} showUnsmoothed the Unsmoothed toggle, off until turned on
 * @property {boolean} compareOriginal Compare with the original: the checks draw the original model
 *   beside the current one; off until turned on
 * @property {boolean} highlightOutside Highlight outside the band: the checks colour what left
 *   its band; off until turned on, and it moves no count or flag
 * @property {import('../chart/threshold_plots.js').ThresholdReading} thresholdReading how
 *   Calibration by threshold reads MCB: against its luck line until another reading is chosen
 * @property {Partial<Record<CheckReport, import('../chart/check_zoom.js').Viewport>>} checkViewport
 *   each zoomed check's viewport, kept for the session and drawn only on the rows it was made
 *   on (chart/check_zoom.js); a check not in it is drawn whole
 * @property {RiskProfiles} risks the Explain tab's risks
 * @property {Record<string, UnsmoothedEntry>} unsmoothed each term's latest line
 *   or refusal, drawn while its fit is the one in force
 * @property {SummaryLevelDisplay} summaryLevelDisplay
 * @property {Record<string, unknown>} zoomByTerm
 * @property {Record<string, string>} groupModeByTerm
 * @property {import('../state/graph_choice.js').GraphChoice} graphChoice the graphs chosen in
 *   Assess, kept in this browser (state/graph_choice.js)
 * @property {import('../state/graph_choice.js').Picker} picker the choice panel below the cards
 * @property {import('../state/compare_view.js').CompareView} compareView Edit against fit's mode
 *   and quantile level in this window (state/compare_view.js)
 * @property {'summary'|'history'|'settings'|'help'} inspectorPane
 * @property {boolean} inspectorOpen
 * @property {{term:string, payload:TermPayload, selection:number[]}|null} preview
 * @property {{term:string, index:number}|null} selectionAnchor the point the next
 *   Shift-click spans from: a source index of `term`, set by a click or a Ctrl/Cmd-click
 * @property {{term:string, from:number, to:number, indices:number[]}|null} selectionSpan
 *   the last Shift-click's span, by source index: from the anchor it spanned from to
 *   the point clicked, and every index it selected. It describes the selection only
 *   while the anchor is still `from` and the selection is still `indices`.
 * @property {Subject} subject what the palette acts on (state/subject.js)
 */
/**
 * The editor's hold, moved only by state/mutation.js: nothing running; a change that holds the
 * editor until it is answered, under the busy overlay (titled `operation`, with `detail`
 * beneath) when `blocking`, with its `job` once a Refit has run for a while; or a change that failed.
 * @typedef {{status:'idle', operation:null, error:null, blocking?:undefined, detail?:undefined, job?:undefined}
 *   |{status:'running', operation:string, error:null, blocking?:boolean, detail?:string, job?:RefitJob}
 *   |{status:'error', operation:string, error:string, blocking?:undefined, detail?:undefined, job?:undefined}
 * } MutationRequestState
 */
/**
 * @typedef {Object} RecoveryRequestState
 * @property {string} message
 * @property {MutationDescriptor|null} retry
 */
/**
 * @typedef {Object} EditorRequestState
 * @property {MutationRequestState} mutation
 * @property {Record<EvidencePanel, EvidenceState>} evidence
 * @property {Partial<Record<AddedGraphKey|FacetKey, EvidenceState>>} graphEvidence each added
 *   graph's evidence and each facet's, made on its first ask and dropped when the graph is removed
 * @property {RecoveryRequestState|null} recovery
 * @property {number} nextSequence
 */
/**
 * @typedef {Object} EditorState
 * @property {{snapshot:EditorSnapshot|null, summary:SummaryPayload|null, chartEpoch:number}} remote
 * @property {EditorViewState} view
 * @property {EditorRequestState} request
 */
/** @typedef {'cv'|'final_fit'} JobKind */
/**
 * A background job's status (/job_start, /job_status). ``progress`` entries
 * carry a ``phase`` ("fold", "fold_done", "curves", "fitting", "carrying") and its details.
 * @typedef {Object} JobStatus
 * @property {string} job_id
 * @property {JobKind} kind
 * @property {'running'|'done'|'failed'|'cancelled'} status
 * @property {Array<Record<string, unknown>>} progress
 * @property {Record<string, unknown>|null} result
 * @property {string|null} [error]
 * @property {boolean} [cancel_requested]
 * @property {number} [started_at]
 * @property {number} [elapsed_s]
 */
/**
 * A Refit's status, in the answer to a /refit_pending that came before its end. ``progress`` holds
 * the last place a search has come to, ``{place, places}``, if any.
 * @typedef {Omit<JobStatus, 'kind'> & {kind:'refit'}} RefitJob
 */
/**
 * @typedef {Object} CVFoldRow
 * @property {number} fold
 * @property {number} n_train
 * @property {number} n_test
 * @property {number|null} fit_time_s
 * @property {boolean} converged
 * @property {number|null} effective_df
 * @property {number|null} [n_reml_iter] rounds of smoothing search, under fit_reml
 * @property {string|null} [score_refused] why the fold has no scores: its held-out rows have no quote
 * @property {Record<string, number|null>} scores
 */
/**
 * One cross-validation run: the supplied result, or Run CV on the current model.
 * @typedef {Object} CVResultPayload
 * @property {string} label
 * @property {'supplied'|'run'} origin
 * @property {number|null} model_revision
 * @property {boolean} stale
 * @property {boolean} [held_out] every row is held out by exactly one fold
 * @property {boolean} [live] a run still going: its folds so far
 * @property {number} [n_folds] how many folds a live run has in all
 * @property {CVFoldRow[]} folds
 * @property {Record<string, number|null>} mean
 * @property {Record<string, number|null>} std
 * @property {Record<string, number>} pooled
 */
/**
 * One fold's curve for a term: ``fold`` is its 0-based number, which picks
 * its colour and its place within a level; ``values`` is null where the
 * fold has no value, a level it never saw.
 * @typedef {{fold:number, label:string, values:Array<number|null>}} CVFoldCurve
 */
/**
 * One term's relativities by fold, each curve re-centred on its
 * exposure-weighted mean log; levels in the model's order.
 * @typedef {Object} CVTermItem
 * @property {string} name
 * @property {string} [label] how the tab names the term; its name when absent
 * @property {string} [short] its name within its group's list
 * @property {string|null} [group] the heading it is listed under; a SuperGLM term has none
 * @property {string|null} [group_key] stable group identity; distinct predictors sharing a label keep separate headings
 * @property {'average'|'spread'|SplicePiece|null} [role] term colour role: SuperLSS parameter or splice piece
 * @property {'levels'|'continuous'} kind
 * @property {number[]|null} x
 * @property {string[]|null} levels
 * @property {number[]} weights
 * @property {string} [weight_label] label for the weight bars; defaults to "exposure" when absent
 * @property {CVFoldCurve[]} folds
 * @property {number[]} fit
 * @property {number[]|null} edited
 * @property {string} [value_label] what the curve shows
 * @property {DisplaySpec} [display] the unit of the curve; absent means relativity
 * @property {boolean} [held] a hand edit Run CV put back on every fold; it has no fold gap
 * @property {number|null} fold_gap
 * @property {number|null} min_correlation
 */
/**
 * The /report payload for the Cross-validation tab.
 * @typedef {Object} CVReportPayload
 * @property {'cv'} report
 * @property {string} title
 * @property {string} note
 * @property {number} model_revision
 * @property {{supplied:boolean, n_folds:number, splitter:string|null, n_rows:number|null}} header
 * @property {number} pending
 * @property {{available:boolean, reason:string|null, note:string|null}} run_cv
 * @property {{available:boolean, reason:string|null, note:string|null, done:boolean, stale:boolean, n_rows:number|null, has_test_split:boolean}} final_fit
 * @property {Array<{name:string, label:string, short:string, lower_is_better:boolean|null}>} metrics a null direction means closer to 1 is better
 * @property {CVResultPayload[]} results
 * @property {{available:boolean, origin:string|null, stale:boolean, note:string|null, terms:CVTermItem[]}} relativities
 * @property {Record<JobKind, JobStatus|null>} jobs
 */
/** @typedef {{panel:EvidencePanel, revision:number, sequence:number}} EvidenceToken */
/** @typedef {{ok:true, snapshot:EditorSnapshot}|{ok:false, skipped?:boolean, error:Error}} ActionResult */
/**
 * @typedef {{ok:true, envelope:StructuralTransitionEnvelope}|
 * {ok:false, skipped?:boolean, error:Error}} StructuralActionResult
 */

/** The reports renderReport draws, in the order the page lists them. */
export const REPORT_VIEWS = Object.freeze(
  /** @type {const} */ (["validation", "cv", "final", "diagnose"])
);

/**
 * The checks shown by default, in the order the overview asks them: cheapest first. Actual over
 * expected and Mean reliability read no simulated replicates; the first simulated check pays for
 * the replicates the others share.
 */
export const CHECK_REPORTS = Object.freeze(
  /** @type {const} */ (["check_ae", "check_mean", "check_pit", "check_residuals", "check_calibration", "check_qq"])
);

/** The added checks, each with what it reads (`GraphArguments`). */
export const GRAPH_ARGUMENTS = Object.freeze(/** @type {Readonly<Record<AddedCheck, Readonly<GraphArguments>>>} */ ({
  check_residual_map: Object.freeze({ kind: "columns", min: 2, max: 2 }),
  check_worm: Object.freeze({ kind: "columns", min: 1, max: 1 }),
  check_exceedance: Object.freeze({ kind: "threshold", min: 1, max: 1 }),
  check_compare: Object.freeze({ kind: "split", min: 0, max: 1, single: true }),
  check_threshold_calibration: Object.freeze({ kind: "none", min: 0, max: 0, single: true }),
}));

/**
 * Each facet: the added graph it is a body of, and the mode of that graph's large view that
 * draws it. A facet reads its parent's arguments, and is held exactly while its parent is.
 */
export const GRAPH_FACETS = Object.freeze(/** @type {Readonly<Record<FacetKind, Readonly<{of: AddedCheck, mode: string}>>>} */ ({
  check_compare_threshold: Object.freeze({ of: "check_compare", mode: "threshold" }),
}));

/**
 * The bodies asked only when the analyst opens their view (or presses Update or Retry): never on
 * a load, an edit or the overview. Twin of Python's `THRESHOLD_REPORTS`.
 */
export const ON_OPEN_REPORTS = Object.freeze(/** @type {const} */ (["check_threshold_calibration", "check_compare_threshold"]));

/** Every panel asked through /report, each with its own evidence. */
export const REPORT_NAMES = Object.freeze(
  /** @type {const} */ ([...REPORT_VIEWS, ...CHECK_REPORTS])
);

export const EVIDENCE_PANELS = Object.freeze(
  /** @type {const} */ (["metrics", "summary", ...REPORT_NAMES])
);

/** @param {unknown} value @returns {value is ReportName} */
export function isReportName(value) {
  return typeof value === "string" && /** @type {readonly string[]} */ (REPORT_NAMES).includes(value);
}

/** @param {unknown} value @returns {value is ReportView} */
export function isReportView(value) {
  return typeof value === "string" && /** @type {readonly string[]} */ (REPORT_VIEWS).includes(value);
}

/** @param {unknown} value @returns {value is CheckReport} */
export function isCheckReport(value) {
  return typeof value === "string" && /** @type {readonly string[]} */ (CHECK_REPORTS).includes(value);
}

/** @param {unknown} value @returns {value is AddedCheck} */
export function isAddedCheck(value) {
  return typeof value === "string" && Object.hasOwn(GRAPH_ARGUMENTS, value);
}

/** @param {unknown} value @returns {value is FacetKind} */
export function isFacetKind(value) {
  return typeof value === "string" && Object.hasOwn(GRAPH_FACETS, value);
}

/** @param {unknown} value @returns {value is GraphKind} */
export function isGraphKind(value) {
  return isCheckReport(value) || isAddedCheck(value);
}

/**
 * A threshold's canonical text: the shortest text that reads back as the same number, "0" for
 * -0, or null for text that is no finite number. Spaces and thousands commas are dropped first.
 * @param {unknown} value a number, or its text as typed @returns {string|null}
 */
export function canonicalThreshold(value) {
  const text = typeof value === "string" ? value.replace(/[\s,]/g, "") : value;
  if (text === "" || (typeof text !== "string" && typeof text !== "number")) return null;
  const number = Number(text);
  return Number.isFinite(number) ? String(number === 0 ? 0 : number) : null;
}

/**
 * Whether `args` are arguments a graph of `kind` reads: as many as it takes, each a name given
 * once, or for a threshold its one canonical number; columns, where `among` is given, each among
 * it.
 * @param {AddedCheck} kind @param {readonly unknown[]} args @param {readonly string[]|null} [among]
 * @returns {args is readonly string[]}
 */
export function readsArguments(kind, args, among = null) {
  const { kind: reads, min, max } = GRAPH_ARGUMENTS[kind];
  if (args.length < min || args.length > max) return false;
  if (!args.every((value) => typeof value === "string" && value !== "") || new Set(args).size !== args.length) return false;
  if (reads === "threshold") return args.every((value) => canonicalThreshold(value) === value);
  return reads !== "columns" || among === null || args.every((name) => among.includes(/** @type {string} */ (name)));
}

const KEY_KIND = ":";
const KEY_INPUTS = "|";

/**
 * A graph's key: a default check's name, or an added graph's kind and arguments, each
 * URI-encoded so a name holding ":" or "|" keeps its place; no argument leaves the tail empty.
 * @param {GraphKind} kind @param {readonly string[]} args
 * @returns {GraphKey}
 */
export function graphKey(kind, args) {
  if (isCheckReport(kind)) return kind;
  return /** @type {AddedGraphKey} */ (`${kind}${KEY_KIND}${args.map(encodeURIComponent).join(KEY_INPUTS)}`);
}

/**
 * The graph a key names, or null for a key no graph has: an unknown kind, arguments its kind does
 * not read (`readsArguments`), or an encoding `graphKey` does not write. An empty tail is no
 * argument.
 * @param {unknown} key
 * @returns {{kind:GraphKind, inputs:string[]}|null}
 */
export function parseGraphKey(key) {
  if (typeof key !== "string") return null;
  if (isCheckReport(key)) return { kind: key, inputs: [] };
  const at = key.indexOf(KEY_KIND);
  const kind = key.slice(0, at);
  if (at < 0 || !isAddedCheck(kind)) return null;
  const tail = key.slice(at + 1);
  /** @type {string[]} */
  let inputs;
  try {
    inputs = tail === "" ? [] : tail.split(KEY_INPUTS).map(decodeURIComponent);
  } catch {
    return null;
  }
  if (!readsArguments(kind, inputs) || graphKey(kind, inputs) !== key) return null;
  return { kind, inputs: [...inputs] };
}

/** @param {unknown} value @returns {value is AddedGraphKey} */
export function isAddedGraphKey(value) {
  return typeof value === "string" && !isCheckReport(value) && parseGraphKey(value) !== null;
}

/**
 * The key of facet `kind` of the added graph `parent`: the parent's key with the facet's kind in
 * place of the parent's, so it carries the parent's arguments as written.
 * @param {FacetKind} kind @param {AddedGraphKey} parent @returns {FacetKey}
 */
export function facetKey(kind, parent) {
  return /** @type {FacetKey} */ (`${kind}${parent.slice(parent.indexOf(KEY_KIND))}`);
}

/**
 * The facet a key names, with its parent's key and arguments, or null for a key that is no
 * facet's: an unknown kind, or a tail its parent's kind does not read (`parseGraphKey`).
 * @param {unknown} key
 * @returns {{kind:FacetKind, parent:AddedGraphKey, inputs:string[]}|null}
 */
export function parseFacetKey(key) {
  if (typeof key !== "string") return null;
  const at = key.indexOf(KEY_KIND);
  const kind = key.slice(0, at);
  if (at < 0 || !isFacetKind(kind)) return null;
  const parent = `${GRAPH_FACETS[kind].of}${key.slice(at)}`;
  const graph = parseGraphKey(parent);
  return graph === null ? null : { kind, parent: /** @type {AddedGraphKey} */ (parent), inputs: graph.inputs };
}

/** @param {unknown} value @returns {value is FacetKey} */
export function isFacetKey(value) {
  return parseFacetKey(value) !== null;
}

/**
 * Whether a key's evidence is kept with the added graphs': an added graph's, or a facet's.
 * @param {unknown} value @returns {value is AddedGraphKey|FacetKey}
 */
export function isGraphEvidenceKey(value) {
  return isAddedGraphKey(value) || isFacetKey(value);
}

/**
 * The kind a key draws and asks /report for: a default check's name, an added graph's kind or a
 * facet's; null for a key that is none of them.
 * @param {unknown} key @returns {GraphKind|FacetKind|null}
 */
export function reportKindOf(key) {
  return parseGraphKey(key)?.kind ?? parseFacetKey(key)?.kind ?? null;
}

/**
 * Whether `key` is asked only when its view is opened (`ON_OPEN_REPORTS`).
 * @param {unknown} key
 */
export function isOnOpenKey(key) {
  const kind = reportKindOf(key);
  return kind !== null && /** @type {readonly string[]} */ (ON_OPEN_REPORTS).includes(kind);
}

/** @returns {EvidenceState} */
export function createEmptyEvidenceState() {
  return {
    status: "idle",
    revision: null,
    inForce: null,
    sequence: 0,
    payload: null,
    error: null,
    retry: null
  };
}
