"""Export pinned rows for the ``sz``, random-effect and group-error mgcv oracle scripts, and merge their fits.

    uv run python tests/oracles/level_effects_mgcv_reference.py export {sz,re,errors} DIR
    Rscript tests/oracles/{factor_smooth_sz,random_effect,group_errors}_mgcv_reference.R DIR
    uv run python tests/oracles/level_effects_mgcv_reference.py merge {sz,re,errors} DIR

The data rows stay as pinned in the fixture; only the R script's outputs, the
recorded R and mgcv versions, and ``generated_at`` are rewritten.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import pandas as pd

FIXTURES = Path(__file__).parents[1] / "fixtures"
FIXTURE = {
    "sz": FIXTURES / "factor_smooth_sz_mgcv_reference.json",
    "re": FIXTURES / "random_effect_mgcv_reference.json",
    "errors": FIXTURES / "group_errors_mgcv_reference.json",
}


def main(command: str, which: str, directory: str) -> None:
    out, path = Path(directory), FIXTURE[which]
    fixture = json.loads(path.read_text(encoding="utf-8"))
    cases = [name for name in fixture if name != "metadata"]
    if command == "export":
        for name in cases:
            for part in ("data", "prediction_data", "unseen_data"):
                if part in fixture[name]:
                    rows = fixture[name][part].items()
                    frame = pd.DataFrame({k: v if isinstance(v, list) else [v] for k, v in rows})
                    frame.to_csv(out / f"{name}_{part}.csv", index=False, float_format="%.17g")
        return
    if command != "merge":
        raise SystemExit(f"unknown command {command!r}; use export or merge")
    for name in cases:
        reference = json.loads((out / f"{name}_reference.json").read_text(encoding="utf-8"))
        if name == "construction":
            fixture[name].update(reference)
        else:
            fixture[name]["reference"] = reference
    versions = json.loads((out / "versions.json").read_text(encoding="utf-8"))
    fixture["metadata"].update(generated_at=datetime.date.today().isoformat(), **versions)
    path.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
