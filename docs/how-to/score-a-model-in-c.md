# Score a fitted model in C

Use `model.to_c()` when you need single-row scores where Python is not: inside a compiled program that must answer in nanoseconds, on a small device, or in another language that can call C. Calling `predict()` on one row takes about a millisecond, most of it reading the DataFrame; the C function takes 10 to 60 nanoseconds. For scoring many rows at once in Python, `predict()` stays the simpler choice.

## Write the header and call it from C

The example below fits electricity load against temperature, hour of the day (a closed curve with `period=24`) and kind of day, then writes a self-contained C99 header to `score.h`:

```python
from pathlib import Path

import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(5)
n = 20_000
df = pd.DataFrame(
    {
        "temperature": rng.uniform(-10, 35, n),
        "hour": rng.uniform(0, 24, n),
        "day": rng.choice(["weekday", "weekend"], n, p=[5 / 7, 2 / 7]),
    }
)
load = 50 + 0.03 * (df["temperature"] - 18) ** 2 + 6 * np.sin(2 * np.pi * (df["hour"] - 9) / 24)
df["load"] = load - 5 * (df["day"] == "weekend") + rng.normal(0, 3, n)

model = sg.SuperGLM(
    family="gaussian",
    terms=[sg.s("temperature"), sg.s("hour", period=24), sg.cat("day", base="weekday")],
)
model.fit_reml(df, df["load"])
Path("score.h").write_text(model.to_c())
```

Name the header `score.h` or similar — never `signal.h`, `math.h` or another standard C header name. Include it from C (`main.c`):

```c
#include <stdio.h>
#include "score.h"

int main(void) {
    printf("%.10f\n", score(21.5, 18.25, SCORE_DAY_WEEKEND));
    return 0;
}
```

Compile and run:

```bash
cc -std=c99 -O2 main.c -o main -lm && ./main
```

```text
49.3655746271
```

That matches `model.predict()` (`49.36557463`). The header is plain C99 (also valid C++), needs only `<math.h>` and `<stdint.h>` with `-lm`, allocates no memory, and holds no state, so several threads can call it together. The text carries no date or path; written on another kind of processor, the same model can differ in the last digit of a number. It returns the prediction itself, after the inverse link (`exp` under a log link, and so on).

## Piecewise curves or whole-number look-up tables

By default `to_c()` writes each curve as its piecewise cubic polynomials. Pass `within=` to write whole-number look-up tables instead, with a proven maximum gap from `predict()` on the scale of the linear predictor:

| | `to_c()` | `to_c(within=0.05)` |
|---|---|---|
| What the header holds | each curve as its cubic pieces | each curve as a look-up table of whole numbers |
| Distance to `predict()` | floating-point rounding | at most 0.05 on the scale of the linear predictor (the prediction itself for Gaussian identity; about 5 per cent under a log link), proved for every input, not sampled; the head states the actual largest gap (0.0401 here) |
| Size of the example | 5 kB | 25 kB |
| Time per row, 2 curves, one core, `-O2` | 13 ns | 7 ns |
| Time per row, 10 curves | 58 ns | 29 ns |

Smaller `within=` means larger tables: halving the gap roughly doubles the number of cells. A header may hold at most about a million cells, else `to_c()` refuses with a message saying what to change.

With `within=`, the header also defines the core (`score_core()`), evaluating the same model in whole numbers only. It takes each input as a whole number and returns the linear predictor in units stated in the head of the header (setting `*no_answer` to `1` where there is no score). It is built for chips without floating point; superglm writes C, not a hardware description language.

## What a C program must know

- **Names and order:** The default function is `score` (`name=` renames it). Arguments appear in term order, named after the columns: `double` for a number or curve, `int` for a factor, and `double offset` last if the model was fitted with an offset. The head of the header lists every argument with its range, and for a date or duration column states the unit (for example, seconds since 1970-01-01).
- **Levels:** Pass a factor's level using the `enum` constant defined in the header (such as `SCORE_DAY_WEEKEND`); the C program maps its own text to that number. Where the model predicts for unseen levels, pass any number past the last constant; otherwise an unlisted number returns `NAN`. Any number below `0` returns `NAN`.
- **Blanks:** Pass `NAN` for a blank numeric input; it follows the term's `missing=` setting, or returns `NAN`. A blank factor has its own `enum` constant where the model handles blanks; without one, pass a number below `0` to get `NAN`.
- **Values outside and refused rows:** Past a curve's ends, the header follows the term's `extrapolation=`. With `within=`, a curve that is not flat past its ends returns `NAN` outside the range stated in the head, which extends the fitted range to the end of its outer cell. Any row that `predict()` refuses returns `NAN`.
- **Compiler flags:** Building with `-ffast-math` stops with an `#error` directive, because `-ffast-math` breaks the `NAN` checks.

## A model of several parameters

`SuperLSS.to_c()` writes one header with one function for each parameter of the distribution. Here is a wind-speed model with both a location and a scale:

```python
wind = pd.DataFrame({"hour": rng.uniform(0, 24, n), "site": rng.choice(["coast", "hill"], n)})
speed = 8 + 2 * np.sin(wind["hour"] / 4) + rng.normal(0, 1 + (wind["site"] == "hill"))

both = sg.SuperLSS(
    sg.GaussianLS(),
    location=[sg.s("hour"), sg.cat("site", base="coast")],
    scale=[sg.cat("site", base="coast")],
).fit_reml(wind, speed)
Path("wind.h").write_text(both.to_c(name="wind"))
```

```c
double centre = wind_location(18.25, WIND_LOCATION_SITE_HILL);
double spread = wind_scale(WIND_SCALE_SITE_HILL);
```

- **Arguments and return values:** Each function returns one column of `predict_parameters()`. It takes only the columns its own parameter reads, or `void` if that parameter has no terms and no offset. When that parameter has offsets, pass their sum as the final `double offset` argument; the comment above the function says which columns and arrays to add.
- **Which function is `predict()`:** The comment at the top of the header names the function that matches `predict()`. Where `predict()` combines several parameters, the comment says so and no single function returns it. `predict()` is `NaN` on every row where any of the functions is, for example where a spread has no value far outside the data, so check them all before you use the mean.
- **Rows without a distribution:** In some families, each parameter can be valid on its own while the combination defines no distribution. Examples are a count hurdle in its mean parametrisation (whose mean must exceed the probability of a count above 0), and the mean form of the generalised gamma or GB2. On such a row, `predict_parameters()` puts `NaN` in the mean column and `predict()` returns `NaN`. Because each C function reads only its own parameter's columns, the mean function still returns a number; the header comment notes this whenever the family has such rows.
- **Factor constants:** Each function defines its own `enum` constants, even when two parameters read the same column (`WIND_LOCATION_SITE_HILL` and `WIND_SCALE_SITE_HILL`), because their fitted levels can differ.
- **Look-up tables (`within=`):** With `within=`, each function keeps within that gap on the scale of its own linear predictor. A link whose domain ends at `0` — such as `"inverse"`, `"inverse_squared"` or a negative-power link — needs care. A linear predictor closer to `0` than the gap can cross `0` when rounded to a table cell: a row the model refuses may get a very large number, and a valid row may get `NAN`. Leave `within=` out for those links.

## Every night together with `update()`

Combine `to_c()` with [nightly updates](update-with-new-rows.md) to refresh the C header without refitting from all past rows:

```text
model.update(known, known["ahead"], last=750)
Path("score.h").write_text(model.to_c())
```

Compile the refreshed header and swap it in. A pickled and reloaded model, or one that has released its training rows, can also be written to C.

## What is refused

Each of the following is refused with a message stating the term and what to do instead:

- `ti()` and any interaction other than a curve by factor;
- a curve by factor combined with `within=`;
- factor smooths;
- curves of degree above 3;
- a custom link or term class not shipped by superglm.

For models that have rating tables, use `export_rating_tables()` instead (see [Deployment](deploy-a-fitted-model.md) and the [Deploy API reference](../api/model/deploy.md)).
