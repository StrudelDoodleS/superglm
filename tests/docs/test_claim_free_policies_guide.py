"""Verify that the *check-claim-free-policies* guide matches its code and stored outputs.

``docs/scripts/claim_free_policies.py`` executes the guide's ``python`` blocks on two public
datasets and records the output in ``tests/fixtures/claim_free_policies_output.txt``. These
tests verify that the page's code blocks, printed ``text`` tables and prose numbers match that
fixture, and also run every block on small synthetic datasets so API changes break here
without needing the public files.
"""

from __future__ import annotations

import re
import warnings
from functools import partialmethod
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/how-to/check-claim-free-policies.md"
OUTPUT = ROOT / "tests/fixtures/claim_free_policies_output.txt"
FENCED = re.compile(r"^```(\w*)\n(.*?)^```$", re.S | re.M)
RAN = re.compile(r"^=== block \d+\n(.*?)^--- output\n(.*?)(?=^=== block|\Z)", re.S | re.M)


def _page_and_output() -> tuple[str, str]:
    return PAGE.read_text(encoding="utf-8"), OUTPUT.read_text(encoding="utf-8")


def test_the_stored_output_was_made_by_the_code_on_the_page() -> None:
    page, output = _page_and_output()
    code = [text for language, text in FENCED.findall(page) if language == "python"]
    assert code
    assert [ran for ran, _ in RAN.findall(output)] == code


def test_each_printed_table_is_what_the_block_before_it_printed() -> None:
    page, output = _page_and_output()
    printed = iter(RAN.findall(output))
    shown = ""
    tables = 0
    for language, text in FENCED.findall(page):
        if language == "python":
            shown = next(printed)[1]
        elif language == "text":
            assert text.strip("\n") and text.strip("\n") in shown
            tables += 1
    assert tables


def test_every_number_in_the_prose_was_printed() -> None:
    """Every decimal or comma-separated number in prose matches a whole token in block output.

    Prevents stale prose figures (and partial matches such as ``9.4`` inside ``19.45``) while
    leaving small unformatted integers and link targets unchecked.
    """
    page, output = _page_and_output()
    prose = re.sub(r"`[^`\n]*`|\[[^]]*\]\([^)]*\)", "", FENCED.sub("", page))
    quoted = re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+", prose)
    printed = {
        number for _, text in RAN.findall(output) for number in re.findall(r"[\d.,]*\d", text)
    }
    assert [number for number in quoted if number not in printed] == []


def _books() -> dict[str, pd.DataFrame]:
    """Build small synthetic motor, health and cost frames matching the guide's column schema.

    Uses 3,000 training and 1,000 held-out rows for motor and health (including one continuous
    interaction and one brand-by-vehicle-age interaction in motor) and 2,000 rows for the cost book.
    """
    rng = np.random.default_rng(3)

    def rows(n: int, factors: str, **numbers: tuple[float, float]) -> pd.DataFrame:
        frame = pd.DataFrame({name: rng.uniform(*ends, n) for name, ends in numbers.items()})
        for name in factors.split():
            frame[name] = rng.choice(["A", "B", "C"], n)
        return frame.assign(exposure=rng.uniform(0.2, 1.0, n))

    def counts(frame: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        size = frame["exposure"].to_numpy()
        return rng.negative_binomial(size, 1 / (1 + rate)).astype(float)

    numbers = {"DrivAge": (18, 90), "VehAge": (0, 20), "BonusMalus": (50, 160)}
    numbers |= {"VehPower": (4, 15), "LogDensity": (0, 10)}
    motor = rows(4000, "Area VehBrand VehGas Region", **numbers)
    pairs = (motor["DrivAge"] - 54) * (motor["BonusMalus"] - 105) / 1500
    pairs += (motor["VehBrand"] == "B") * (motor["VehAge"] - 10) / 8
    motor["claims"] = counts(motor, np.exp(motor["BonusMalus"] / 100 - 1 + pairs))
    labels = "gender product policy_type reimbursement channel habitat climate"
    health = rows(4000, labels, age=(0, 90), seniority=(0, 40))
    health["services"] = np.where(rng.random(4000) < 0.2, 0, 1 + counts(health, np.full(4000, 5)))
    health["policy"] = rng.integers(0, 1000, 4000)
    book = rows(2000, "area", age=(18, 80))
    book["cost"] = np.where(rng.random(2000) < 0.4, rng.gamma(2, 1.5, 2000), 0)
    books = {"book": book}
    for frame, fitted, checked in ((motor, "train", "test"), (health, "people", "held_out")):
        frame["Exposure"], frame["LogExposure"] = frame["exposure"], np.log(frame["exposure"])
        books[fitted] = frame.iloc[:3000]
        books[checked] = frame.iloc[3000:].reset_index(drop=True)
    return books


@pytest.mark.docs
def test_the_page_runs_on_small_made_up_books(monkeypatch) -> None:
    """Run every ``python`` block on the page sequentially on small synthetic datasets.

    Guards readers against broken guide code after an API change (the generic documentation
    example harness exempts this page in favour of this test). Limits REML to three iterations
    and checks that interaction screening recovers both pair kinds and every column sums to all
    positive-claim rows.
    """
    rounds = partialmethod(sg.SuperLSS.fit_reml, max_reml_iter=3)
    monkeypatch.setattr(sg.SuperLSS, "fit_reml", rounds)
    names: dict[str, object] = _books()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for number, (language, code) in enumerate(FENCED.findall(_page_and_output()[0])):
            if language == "python":
                exec(compile(code, f"{PAGE.name}, fence {number}", "exec"), names)
    assert {"ti", "spline_cat"} <= set(names["found"]["kind"])
    seen = names["any_claim"].groupby("column")["seen"].sum()
    assert set(seen) == {np.sum(names["test"]["claims"] > 0)} and len(seen) == 10
