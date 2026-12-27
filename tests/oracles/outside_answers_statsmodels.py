"""Generate statsmodels reference numbers for ``tests/test_outside_answers.py``.

Fits a plain binomial GLM (no smooth terms) using statsmodels 0.15.0 (BSD-3-Clause) and
writes the ``"statsmodels"`` block of ``tests/fixtures/outside_answers.json``. Run from the
repository root after ``outside_answers_books.py``:

    python tests/oracles/outside_answers_statsmodels.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def design(rows):
    levels = pd.get_dummies(pd.Categorical(rows.region, list("ABCDE")), dtype=float).iloc[:, 1:]
    return np.column_stack([np.ones(len(rows)), rows.age, levels])


def main():
    book = pd.read_csv(FIXTURES / "outside_answers" / "policies.csv")
    at = pd.DataFrame({"age": [19, 33, 47, 58, 71, 80], "region": list("ABCDEB")})
    fit = sm.GLM(book.sale, design(book), family=sm.families.Binomial()).fit(tol=1e-14, maxiter=100)
    X = design(at)
    chance = fit.get_prediction(X)
    kept = {
        "versions": {"statsmodels": statsmodels.__version__},
        "sale_plain": {
            "call": "GLM(sale ~ age + region, Binomial()).fit()",
            "link": list(X @ fit.params),
            "error": list(np.sqrt(np.einsum("ij,jk,ik->i", X, fit.cov_params(), X))),
            "chance": list(chance.predicted),
            "loglik": fit.llf,
        },
    }
    file = FIXTURES / "outside_answers.json"
    blocks = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    blocks["statsmodels"] = json.loads(
        json.dumps(kept, default=float), parse_float=lambda v: float(f"{float(v):.12g}")
    )
    text = ",\n".join(
        f' "{name}": {{\n'
        + ",\n".join(f'  "{k}": {json.dumps(v, separators=(",", ":"))}' for k, v in block.items())
        + "\n }"
        for name, block in sorted(blocks.items(), key=lambda item: item[0].lower())
    )
    file.write_text(f"{{\n{text}\n}}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
