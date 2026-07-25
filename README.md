# quantile-regression-scratch

Quantile regression implemented from scratch: the pinball loss minimized with `scipy.optimize.minimize`, sweeping five quantile levels to trace out a conditional distribution.

Ordinary least squares answers one question — the conditional **mean** of y given x. Plenty of real questions are about the edges instead: the 95th percentile of latency, the 5th percentile of revenue, the spread of delivery times as load grows. When noise is heteroscedastic (its scale changes with x), the mean line is at its least informative, because no single line describes both the center and the widening spread.

Quantile regression fixes this by swapping the squared error for the **pinball loss**. For target quantile `w` and residual `r = y − ŷ`:

```
loss_w(r) = w · r        if r ≥ 0    (under-prediction)
          = (w − 1) · r  if r < 0    (over-prediction)
```

The asymmetry is the entire mechanism. At `w = 0.9`, under-predicting costs 9× more than over-predicting, so the optimizer pushes the line up until only about 10% of points sit above it. As `w` increases, the fitted line moves upward toward higher quantiles — fitting several values of `w` yields a fan of lines that describes the whole conditional distribution, not just its center.

Optimal weights come from `scipy.optimize.minimize` (Nelder–Mead by default, since the piecewise-linear objective has kinks that gradient-based methods dislike; the least-squares solution warm-starts the search). A fitted model is verified two ways: **coverage** (the share of points below the `w`-line should be ≈ `w`) and **monotonicity** (lines must not cross as `w` grows).

## How it flows

```mermaid
flowchart LR
    D["synthetic data<br/>y = 2x + 1 + noise(x)"] --> L["pinball_loss(y, ŷ, w)"]
    L --> M["scipy.optimize.minimize<br/>(Nelder-Mead, OLS warm start)"]
    M --> F["QuantileFit per w<br/>w ∈ {0.05, 0.25, 0.5, 0.75, 0.95}"]
    F --> C["coverage check:<br/>P(y ≤ line) ≈ w"]
    F --> P["fan chart:<br/>quantiles.png"]
```

## Code map

| File | Responsibility |
|------|----------------|
| `quantile_regression.py` | The whole method: `pinball_loss` (asymmetric objective), `predict` (linear model), `fit_quantile` (one level, via `minimize`), `fit_quantiles` (the sweep), `coverage` (empirical validation) |
| `demo.py` | Generates heteroscedastic data, fits the five levels, prints a coverage table, contrasts the median fit with OLS under pinball loss, saves `quantiles.png` |
| `tests/test_quantile.py` | Asymmetry of the loss, parameter recovery, coverage ≈ w, monotone non-crossing lines, steeper upper-quantile slope under heteroscedastic noise |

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
