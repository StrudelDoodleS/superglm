"""Excel renderer for rating-table export payloads."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest
from os import PathLike
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from superglm.export.rating_tables import ONE_TURN, as_cell
from superglm.features.missing import LEVEL

_TERM_COLUMNS = (
    ("Term", "term"),
    ("Group", "group"),
    ("Kind", "kind"),
    ("Estimate", "estimate"),
    ("Std Error", "std_error"),
    ("Statistic", "statistic"),
    ("Statistic Type", "statistic_type"),
    ("P Value", "p_value"),
    ("CI Lower", "ci_lower"),
    ("CI Upper", "ci_upper"),
    ("EDF", "edf"),
    ("Lambda", "smoothing_lambda"),
    ("Active", "active"),
    ("Significance", "significance"),
    ("Warning", "warning"),
)
_TERM_NUMERIC_COLUMNS = frozenset(
    {"Estimate", "Std Error", "Statistic", "P Value", "CI Lower", "CI Upper", "EDF", "Lambda"}
)

# Blocks are placed by their own widths (``_main_effect_start_columns``): an ordinary one is
# key, relativity and weight, a ppform block is seven wide. The downstream loader finds blocks
# by a header signature with ``relativity`` at +1 and ``weight`` at +2, so anything a block adds
# goes to the right of these three. Blocks sit end to end with no blank column, so an
# all-three-wide layout lands on columns 1, 4, 7.
_MAIN_EFFECT_BLOCK_GAP = 0


def _main_effect_start_columns(blocks) -> list[int]:
    """The first column of each main-effect block, by cumulative width.

    Every caller that places or re-reaches a block goes through this, so placement, number
    formats, piecewise notes and key-column widths agree about where a block is.
    """
    starts: list[int] = []
    column = 1
    for block in blocks:
        starts.append(column)
        column += len(block.table.columns) + _MAIN_EFFECT_BLOCK_GAP
    return starts


# Payload rules whose blocks hold multiplicative relativities.
_PRODUCT_RULES = {"identity", "floor_plus_product", "reciprocal"}

_MAIN_EFFECT_TITLE_ROW = 5
_MAIN_EFFECT_NOTE_ROW = 6
_MAIN_EFFECT_HEADER_ROW = 7

# Piecewise Relativity and log-value columns are interpolated directly: twelve decimal places.
_PIECEWISE_NUMBER_FORMAT = "0.000000000000"

# The ppform exact-form columns: coefficients are signed log-space numbers of unbounded
# scale, so they get significant digits (scientific), not decimal places.
_PPFORM_NUMBER_FORMAT = "0.00000000000000E+00"

# Formats keyed by a column's role, read from the header the block declares, because
# blocks differ in width and a position rule like ``column % 3`` misfires on a wider block.
_MAIN_EFFECT_ROLE_FORMATS = {
    "Relativity": "0.000000",
    "Weight": "#,##0.00",
}

# Per-unit and per-step numeric factors are raised to a power or multiplied by large
# values, so rounding error magnifies; display ten decimal places.
_PER_UNIT_NUMBER_FORMAT = "0.0000000000"
_PER_UNIT_KINDS = ("numeric", "offset_per_unit")

# The base relativity cell (``C2``, above the first block, so the per-block pass never
# reaches it). It multiplies every row of the tariff, and under ``centering="mean"``
# carries the transferred centering constant, so a displayed 0.37 for 0.3719954 is a
# 5.4e-03 error on every risk. It is ``exp(intercept)`` with unbounded magnitude, so
# the format is scientific, not fixed-decimal. ``General`` is rejected because ECMA-376
# s18.8.30 budgets it in display characters (leading zeros count) and then switches to
# exponential with no pinned precision; ``0.0000000000E+00`` gives eleven significant
# digits at every magnitude. Per-unit odds-ratio and amount columns, and any
# odds-ratio or amount column containing a non-zero value below 0.001, share it.
_BASE_RELATIVITY_CELL = "C2"
_BASE_RELATIVITY_NUMBER_FORMAT = "0.0000000000E+00"

# A block's key column is not prose, so it is exempt from ``_autosize``'s 36-character
# cap: Excel clips an interval string, leaving a plausible but wrong right edge. A float64
# ``repr`` is at most 24 characters, so the widest interval is
# ``[`` + 24 + ``, `` + 24 + ``)`` = 52, plus the two columns of padding.
_KEY_COLUMN_MAX_WIDTH = 1 + 24 + 2 + 24 + 1 + 2


def _resolve_workbook_target(
    target: str | PathLike[str] | BinaryIO,
) -> Path | BinaryIO:
    if isinstance(target, str | PathLike):
        out = Path(target)
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    return target


def _add_excel_table(
    ws,
    *,
    display_name: str,
    min_row: int,
    max_row: int,
    min_col: int,
    max_col: int,
) -> None:
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    reference = f"{get_column_letter(min_col)}{min_row}:{get_column_letter(max_col)}{max_row}"
    table = Table(displayName=display_name, ref=reference)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    ws.add_table(table)


def _put(ws, row: int, column: int, value):
    """Write ``value`` into one worksheet cell and return the cell.

    Values a worksheet cannot hold accurately (converted via ``as_cell``) and values
    openpyxl refuses (such as ``pd.Interval`` labels) are written as text. All strings
    keep data type ``"s"`` so error-like labels stay literal text, and strings starting
    with ``=``, ``+``, ``-`` or ``@`` set ``quotePrefix`` so spreadsheets never evaluate
    them as formulas.
    """
    value = as_cell(value)
    cell = ws.cell(row=row, column=column)
    try:
        cell.value = value
    except ValueError:
        cell.value = value = str(value)
    if isinstance(value, str):
        cell.data_type, cell.quotePrefix = "s", value.startswith(("=", "+", "-", "@"))
    return cell


def _write_summary_sheet(ws, summary) -> None:
    from openpyxl.styles import Alignment, Font

    ws["A1"] = "Model Summary"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A3"] = "Fit and model overview"
    ws["A3"].font = Font(bold=True)

    overview_header_row = 4
    overview_headers = ("Section", "Metric", "Value")
    for column, header in enumerate(overview_headers, start=1):
        ws.cell(row=overview_header_row, column=column, value=header).font = Font(bold=True)
    for row_number, overview_row in enumerate(summary.overview, start=overview_header_row + 1):
        ws.cell(row=row_number, column=1, value=overview_row.section)
        ws.cell(row=row_number, column=2, value=overview_row.metric)
        value_cell = ws.cell(row=row_number, column=3, value=overview_row.value)
        if isinstance(overview_row.value, int) and not isinstance(overview_row.value, bool):
            value_cell.number_format = "0"
        elif isinstance(overview_row.value, float):
            value_cell.number_format = "0.000000"

    overview_end_row = overview_header_row + len(summary.overview)
    _add_excel_table(
        ws,
        display_name="ModelOverview",
        min_row=overview_header_row,
        max_row=overview_end_row,
        min_col=1,
        max_col=len(overview_headers),
    )

    term_header_row = overview_end_row + 3
    for column, (header, _) in enumerate(_TERM_COLUMNS, start=1):
        ws.cell(row=term_header_row, column=column, value=header).font = Font(bold=True)

    term_rows = summary.terms or (None,)
    for row_number, term_row in enumerate(term_rows, start=term_header_row + 1):
        for column, (header, attribute) in enumerate(_TERM_COLUMNS, start=1):
            value = None if term_row is None else getattr(term_row, attribute)
            cell = _put(ws, row_number, column, value)
            if value is not None and header in _TERM_NUMERIC_COLUMNS:
                cell.number_format = "0.000000E+00" if header == "P Value" else "0.000000"

    term_end_row = term_header_row + len(term_rows)
    _add_excel_table(
        ws,
        display_name="TermInference",
        min_row=term_header_row,
        max_row=term_end_row,
        min_col=1,
        max_col=len(_TERM_COLUMNS),
    )

    notes_header_row = term_end_row + 3
    ws.cell(row=notes_header_row, column=1, value="Notes").font = Font(bold=True)
    for row_number, note in enumerate(summary.notes, start=notes_header_row + 1):
        cell = ws.cell(row=row_number, column=1, value=note)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    ws.freeze_panes = "A5"


def _write_dataframe(
    ws, df: pd.DataFrame, start_row: int, start_col: int, formats: Sequence[str | None] = ()
) -> int:
    """Write ``df`` with bold headers and per-column ``formats``, returning the last row index."""
    from openpyxl.styles import Font

    for c, column in enumerate(df.columns, start=start_col):
        cell = _put(ws, start_row, c, column)
        cell.font = Font(bold=True)
    for r, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for c, (value, number_format) in enumerate(zip_longest(row, formats), start=start_col):
            cell = _put(ws, r, c, value)
            if number_format is not None:
                cell.number_format = number_format
    return start_row + len(df)


def _piecewise_interpolation_note(
    table: pd.DataFrame, extrapolation: str, centering_shift: float = 0.0
) -> str:
    """The interpolation and extrapolation rule for one piecewise block.

    Derived from the block's own printed columns, so a reader can check the stated slopes
    against the two end rows. Slopes are written at full round-trip precision: a rounded
    boundary slope would silently put a discrepancy back into the tariff outside the rated
    range. The claim holds in both centerings; under ``centering="mean"`` the note states the
    constant the block was shifted by, which the exported base relativity carries back. The
    out-of-range rule is the term's ``extrapolation`` parameter: flat beyond the outermost
    knots (default) or extending the boundary segments.
    """
    table = table[[label != LEVEL for label in table.iloc[:, 0]]]
    knots = [float(value) for value in table.iloc[:, 0]]
    # Piecewise interpolation acts on the last column: the log factor, or Amount on additive links.
    value, line = table.columns[1], table.columns[-1]
    interpolate = f"Interpolate linearly on {line}"
    interpolate += f" (equivalently, geometrically on {value}). " if value != line else ". "
    # The exactness claim, stated in the sheet itself, with the centering
    # constant named so a reader can check the two exports against each other.
    # Printed at full round-trip precision for the same reason the boundary
    # slopes are: it is the number that reconciles this block with the base.
    scope = (
        " Exact reproduction of the fitted model holds in either centering."
        if centering_shift == 0.0
        else (
            " Exact reproduction of the fitted model holds in either centering: "
            f"these {line} values are the fitted ones less {centering_shift}, "
            f"and the base{' relativity' if value == 'Relativity' else ''} carries that constant back."
        )
    )
    if extrapolation == "extend":
        log_relativity = [float(value) for value in table[line]]
        slope_low = (log_relativity[1] - log_relativity[0]) / (knots[1] - knots[0])
        slope_high = (log_relativity[-1] - log_relativity[-2]) / (knots[-1] - knots[-2])
        return (
            interpolate
            + (
                "Beyond the tabulated range the boundary segments continue: "
                f"below {knots[0]} use slope {slope_low}; "
                f"above {knots[-1]} use slope {slope_high}."
            )
            + scope
        )
    if extrapolation == "error":
        return (
            interpolate
            + (
                f"Values outside [{knots[0]}, {knots[-1]}] are not rated: the model "
                "refuses them (extrapolation='error')."
            )
            + scope
        )
    return (
        interpolate
        + (
            "Beyond the tabulated range hold the end rows flat: "
            f"below {knots[0]} use the {knots[0]} row; "
            f"above {knots[-1]} use the {knots[-1]} row."
        )
        + scope
    )


def _decimals_or_digits(values, per_unit: bool) -> str:
    """Return six-decimal format, or eleven-digit scientific format when precision requires it.

    Uses scientific format for per-unit columns (which scale with large inputs) and whenever any
    non-zero value has magnitude below ``1e-3`` (where six decimals show fewer than four digits).
    """
    sizes = pd.DataFrame(values).apply(pd.to_numeric, errors="coerce").abs()
    small = ((sizes > 0.0) & (sizes < 1e-3)).any(axis=None)
    return _BASE_RELATIVITY_NUMBER_FORMAT if per_unit or small else "0.000000"


def _main_effect_number_format(block, column: str) -> str | None:
    """Return the Excel number format for one column of a main-effect block, or ``None``.

    ``Relativity`` and ``Weight`` are matched by heading so the lookup columns of a ppform block
    format like a binned block, while its polynomial coefficients use scientific notation.
    ``Odds ratio`` and ``Amount`` columns use :func:`_decimals_or_digits`.
    """
    per_unit = block.kind in _PER_UNIT_KINDS
    if column in ("Odds ratio", "Amount"):
        return _decimals_or_digits(block.table[column], per_unit)
    if block.kind == "piecewise":
        return _PIECEWISE_NUMBER_FORMAT
    if column == "Relativity" and per_unit:
        return _PER_UNIT_NUMBER_FORMAT
    other = _PPFORM_NUMBER_FORMAT if block.kind == "continuous_ppform" else None
    return _MAIN_EFFECT_ROLE_FORMATS.get(column, other)


def main_effect_formats(block) -> list[str | None]:
    """Return per-column Excel number formats for ``block``, with ``None`` for the key column."""
    return [None, *(_main_effect_number_format(block, name) for name in block.table.columns[1:])]


def _per_unit_offset_note(name: str, value: str) -> str:
    """The multiply rule for one per-unit offset block, stated on the sheet.

    A ``Numeric`` block and a per-unit offset block have the same shape (one row keyed
    ``per_unit`` with a ``Relativity`` and a ``Weight``) but different arithmetic:
    ``Relativity ** x`` for the estimated numeric coefficient, ``Relativity * x`` for the
    offset, whose coefficient is 1 by construction. ``RatingTableBlock.kind`` is not written to
    the workbook, so this note is the consumer's routing information. It holds for both
    declared (keyed on the named source column) and undeclared (the offset multiplier the
    consumer computes; ``Relativity`` is exactly 1.0) forms. It states that no rated range
    exists, since nothing is estimated and there is no extrapolation rule.
    """
    if value == "Amount":
        return (
            f"Multiply {name} by the Amount below: amount = {name} x Amount. "
            "Nothing here is estimated: the relation is exact at any value, with no range limits."
        )
    return (
        f"Multiply this risk's {name} by the {value} below: "
        f"factor = {name} x {value}. "
        f"NOT {value} to the power of {name} -- a Numeric term exports an "
        "identically shaped per_unit row that does take the power rule, and the "
        "block's kind is not written to this sheet, so this note is what "
        "separates them. "
        "An offset's coefficient is 1 by construction, so nothing here is "
        "estimated: the relation is exact, it carries no rated range and no "
        "extrapolation rule, and it holds above the largest value the fit saw."
    )


def _ppform_evaluation_note(
    name: str, extrapolation: str | None, one_turn: str | None = None, value: str = "Relativity"
) -> str:
    """Return the sheet note explaining how to evaluate one ppform block.

    Bounded rows use the cubic formula; unbounded tail rows read ``Relativity`` directly because
    infinite bounds make ``u`` NaN. Under ``extrapolation="error"`` there are no tail rows. For a
    closed curve, ``one_turn`` (from ``one_turn_note``) replaces the tail sentence.
    """
    cubic = "a + u*(b + u*(c + u*d))"
    formula = (
        f"Evaluate this block: u = ({name} - lower) / (upper - lower) from the "
        f"interval key, then {f'amount = {cubic}' if value == 'Amount' else f'factor = EXP({cubic})'}."
    )
    if one_turn is not None:
        return f"{formula} {one_turn}"
    if extrapolation == "error":
        return formula + (
            " Every row is bounded -- this term declines to predict outside its "
            f"fitted range, so a {name} matching no row has no factor here. "
            "Read the closing bracket: rows are [lower, upper) except the last, "
            "which is [lower, upper] so that the boundary itself has a row."
        )
    return formula + (
        " EXCEPT on the first and last rows, whose interval is unbounded (-inf "
        f"or inf): those are CONSTANT pieces, so read {value} and stop. Do "
        "not apply the formula to them -- u is not a number on an infinite "
        "width, and the zero coefficients do not make it one."
    )


def _block_note(block) -> str:
    """Return the note printed above ``block``: its kind-specific rule followed by ``block.note``.

    Workbooks do not store ``RatingTableBlock.kind``, so this note tells readers how to evaluate
    the block.
    """
    value, own = block.table.columns[1], block.note or ""
    if block.kind == "piecewise":
        rule = _piecewise_interpolation_note(
            block.table, block.extrapolation or "clip", block.centering_shift
        )
    elif block.kind == "offset_per_unit":
        rule = _per_unit_offset_note(block.name, value)
    elif block.kind == "continuous_ppform":
        one_turn = own if own.startswith(ONE_TURN) else None
        rule = _ppform_evaluation_note(block.name, block.extrapolation, one_turn, value)
        own = "" if one_turn else own
    else:
        return own
    return f"{rule} {own}".rstrip()


def _characters(cell) -> int:
    """Return the greater of ``cell``'s stored text length and its formatted display width.

    Prevents Excel from displaying ``########`` when formatted numbers exceed the raw text length.
    """
    shown = stored = "" if cell.value is None else str(cell.value)
    whole, _, rest = cell.number_format.partition(".")
    places, scientific, _ = rest.partition("E")
    if places and isinstance(cell.value, int | float):
        commas, kind = "," * ("," in whole), "E" if scientific else "f"
        shown = f"{cell.value:{commas}.{len(places)}{kind}}"
    return max(len(stored), len(shown))


def _autosize(ws) -> None:
    from openpyxl.utils import get_column_letter

    for column_cells in ws.columns:
        letter = get_column_letter(column_cells[0].column)
        longest = max(map(_characters, column_cells))
        ws.column_dimensions[letter].width = min(max(longest + 2, 12), 36)


def _widen_block_key_columns(ws, main_effects) -> None:
    """Let each block's key column fit its own keys, past the prose cap.

    Only the FIRST column of each main-effect block, because that is the one
    holding the keys a reader looks a risk up by; the ``Relativity`` and
    ``Weight`` columns beside it are formatted numbers and are already short.
    The cap stays, at the width the printer can actually produce, so the rule
    is still a bound rather than "as wide as it takes".
    """
    from openpyxl.utils import get_column_letter

    for start_col in _main_effect_start_columns(main_effects):
        letter = get_column_letter(start_col)
        longest = max(
            (len(str(cell.value)) for cell in ws[letter] if cell.value is not None),
            default=0,
        )
        ws.column_dimensions[letter].width = min(
            max(ws.column_dimensions[letter].width or 0, longest + 2),
            _KEY_COLUMN_MAX_WIDTH,
        )


def _write_rating_blocks(ws, tables) -> None:
    """Write the base cell, side-by-side main effects from row 5, and interactions below them."""
    from openpyxl.styles import Font

    ws.freeze_panes = "A8"
    ws["A2"] = "Base"
    ws["A2"].font = Font(bold=True)
    ws[_BASE_RELATIVITY_CELL] = float(tables.base_relativity)
    ws[_BASE_RELATIVITY_CELL].number_format = _BASE_RELATIVITY_NUMBER_FORMAT

    last_row = _MAIN_EFFECT_HEADER_ROW + 1
    for block, start_col in zip(
        tables.main_effects, _main_effect_start_columns(tables.main_effects), strict=True
    ):
        _put(ws, _MAIN_EFFECT_TITLE_ROW, start_col, block.name).font = Font(bold=True)
        if note := _block_note(block):
            ws.cell(row=_MAIN_EFFECT_NOTE_ROW, column=start_col, value=note)
        formats = main_effect_formats(block)
        end_row = _write_dataframe(ws, block.table, _MAIN_EFFECT_HEADER_ROW, start_col, formats)
        last_row = max(last_row, end_row)

    for block in tables.interactions:
        title_row = last_row + 3
        _put(ws, title_row, 1, block.name).font = Font(bold=True)
        if block.note:
            ws.cell(row=title_row + 1, column=1, value=block.note)
        cells = block.table.iloc[:, 1:]
        number_format = "0.000000" if block.per is None else _PER_UNIT_NUMBER_FORMAT
        if tables.rule not in _PRODUCT_RULES:
            number_format = _decimals_or_digits(cells, block.per is not None)
        formats = [None, *[number_format] * cells.shape[1]]
        last_row = _write_dataframe(ws, block.table, title_row + 2, 1, formats)


def write_rating_table_workbook(
    payload,
    target: str | PathLike[str] | BinaryIO,
    *,
    sheet_name: str,
    summary_sheet_name: str,
    impact_sheet_name: str,
) -> None:
    """Write an exported rating-table payload to an Excel workbook.

    Writes the base value in ``C2`` and, on every link except a plain log link, prints the
    combining rule in ``A4``.
    """

    from openpyxl import Workbook

    out = _resolve_workbook_target(target)
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name
    if payload.rule != "identity":
        ws["A4"] = payload.note

    _write_rating_blocks(ws, payload)

    impact_ws = wb.create_sheet(impact_sheet_name)
    _write_dataframe(impact_ws, payload.discretization_impact, 1, 1)

    summary_ws = wb.create_sheet(summary_sheet_name)
    _write_summary_sheet(summary_ws, payload.summary)

    for sheet in wb.worksheets:
        _autosize(sheet)

    _widen_block_key_columns(ws, payload.main_effects)

    summary_ws.column_dimensions["A"].width = 32
    summary_ws.column_dimensions["B"].width = 24
    for column in "CDEFGHIJKLMNO":
        summary_ws.column_dimensions[column].width = min(
            max(summary_ws.column_dimensions[column].width, 14),
            18,
        )
    wb.save(out)


def write_lss_rating_table_workbook(
    payload,
    target: str | PathLike[str] | BinaryIO,
    *,
    summary_sheet_name: str = "Summary",
) -> None:
    """Write a SuperLSS rating-table payload: one sheet per parameter, then a summary.

    A parameter's sheet holds its base in ``C2``, its floor in ``C3`` where the parameter is a
    floor plus the product, and the sentence saying how the parameter follows from the base and
    the blocks in ``A4``; the blocks follow, laid out as on a SuperGLM sheet.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font

    out = _resolve_workbook_target(target)
    wb = Workbook()
    wb.remove(wb.active)
    for table in payload.parameters:
        ws = wb.create_sheet(table.quantity)
        ws["A1"] = f"{table.quantity} ({table.parameter} parameter)"
        ws["A1"].font = Font(bold=True)
        if table.rule == "floor_plus_product":
            ws["A3"] = "Floor"
            ws["A3"].font = Font(bold=True)
            ws["C3"] = float(table.floor)
        ws["A4"] = table.note
        _write_rating_blocks(ws, table)
        _autosize(ws)
        ws.column_dimensions["A"].width = 32
        _widen_block_key_columns(ws, table.main_effects)

    # Only a floored log link has a floor to read: the column is left out when no parameter has one.
    has_floor = any(t.floor for t in payload.parameters)
    source = "product" if {t.rule for t in payload.parameters} <= _PRODUCT_RULES else "tables"
    summary = pd.DataFrame(
        [
            {
                "Parameter": t.label,
                "Name in code": t.parameter,
                "Table": t.quantity,
                "Link": t.link,
                f"Parameter follows from the {source} by": t.rule,
                **({"Floor": t.floor} if has_floor else {}),
                "Base": t.base_relativity,
                "How to read it": t.note,
            }
            for t in payload.parameters
        ]
    )
    ws = wb.create_sheet(summary_sheet_name)
    row = _write_dataframe(ws, summary, 1, 1) + 2
    for sentence in payload.omitted.values():
        ws.cell(row=row, column=1, value=sentence)
        row += 1
    if payload.notes:
        ws.cell(row=row + 1, column=1, value="Notes").font = Font(bold=True)
        for row, sentence in enumerate(payload.notes, start=row + 2):
            ws.cell(row=row, column=1, value=sentence)
    _autosize(ws)
    wb.save(out)
