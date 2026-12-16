# Quantile regression from scratch

Quantile regression implemented from scratch: the pinball loss minimized with `scipy.optimize.minimize`, sweeping five quantile levels to trace out a conditional distribution.

Ordinary least squares answers one question — the conditional **mean** of y given x. Plenty of real questions are about the edges instead: the 95th percentile of latency, the 5th percentile of revenue, the spread of delivery times as load grows. When noise is heteroscedastic (its scale changes with x), the mean line is at its least informative, because no single line describes both the center and the widening spread.

Quantile regression minimizes the **pinball loss**. For target quantile $`w`$ and residual $`r=y-\hat y`$, the loss is

```math
\ell_w(r)=w\max(r,0)+(1-w)\max(-r,0)
```

At $`w=0.9`$, an underprediction costs nine times as much as an overprediction of the same size. The fitted line should have about 90% of observations below it. Fitting several levels shows how the conditional spread varies with the input.

The solver starts from the least-squares estimate and uses Nelder–Mead by default. Inspect **coverage** (the share of observations below each line) and **monotonicity** (whether higher quantiles stay above lower ones). Separate fits can cross, so check both properties.

## How it flows

![Quantile regression from scratch · Architecture and data flow](docs/architecture.svg)

## Code map

| File | Responsibility |
|------|----------------|
| [`quantile_regression.py`](quantile_regression.py) | The whole method: `pinball_loss` (asymmetric objective), `predict` (linear model), `fit_quantile` (one level, via `minimize`), `fit_quantiles` (the sweep), `coverage` (empirical validation) |
| [`demo.py`](demo.py) | Generates heteroscedastic data, fits the five levels, prints a coverage table, contrasts the median fit with OLS under pinball loss, saves `quantiles.png` |
| [`tests/test_quantile.py`](tests/test_quantile.py) | Asymmetry of the loss, parameter recovery, coverage ≈ w, monotone non-crossing lines, steeper upper-quantile slope under heteroscedastic noise |

## Run it

```bash
pip install -r requirements.txt
python demo.py                     # coverage table + quantiles.png
python -m tests.test_quantile      # sanity tests (or: pytest)
```

Expected demo output: each fitted line's empirical coverage lands within a few points of its target `w`, the slope of the `w = 0.95` line exceeds the slope of the `w = 0.05` line (the fan opens because noise grows with x), and OLS never beats the median fit on `w = 0.5` pinball loss.

## Notes

- Nelder–Mead is fine for the small parameter counts here (intercept + a few slopes). For high-dimensional problems, quantile regression is usually solved as a linear program or with subgradient methods.
- Quantile crossing (fitted lines intersecting for nearby `w`) can occur with independently fitted levels on small data; the test suite checks the sweep stays monotone on the demo data.
- The same pinball objective powers quantile forecasting in gradient-boosting libraries (e.g. `objective="quantile"` in [LightGBM](https://github.com/microsoft/LightGBM) or `loss="quantile"` in [scikit-learn](https://github.com/scikit-learn/scikit-learn)'s `GradientBoostingRegressor`) — this repo is the minimal version of what those implement.
