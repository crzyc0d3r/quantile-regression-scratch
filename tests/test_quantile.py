"""Sanity tests. Run with ``python -m tests.test_quantile`` (or pytest)."""
from __future__ import annotations

import numpy as np

from quantile_regression import (
    QuantileFit,
    coverage,
    fit_quantile,
    fit_quantiles,
    pinball_loss,
)


def _data(n=400, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, size=n)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.5 + 0.35 * x)
    return x.reshape(-1, 1), y


def test_pinball_loss_asymmetry():
    y_true = np.array([1.0])
    # under-prediction by 1 at w=0.9 costs 0.9; over-prediction costs 0.1
    assert abs(pinball_loss(y_true, np.array([0.0]), 0.9) - 0.9) < 1e-12
    assert abs(pinball_loss(y_true, np.array([2.0]), 0.9) - 0.1) < 1e-12


def test_pinball_loss_zero_at_perfect_fit():
    y = np.array([1.0, 2.0, 3.0])
    assert pinball_loss(y, y, 0.5) == 0.0


def test_median_fit_recovers_line():
    X, y = _data()
    fit = fit_quantile(X, y, 0.5)
    assert abs(fit.theta[1] - 2.0) < 0.25  # slope near the true 2.0
    assert abs(fit.theta[0] - 1.0) < 0.75  # intercept near the true 1.0


def test_coverage_tracks_w():
    X, y = _data()
    for w in (0.05, 0.25, 0.5, 0.75, 0.95):
        cov = coverage(fit_quantile(X, y, w), X, y)
        assert abs(cov - w) < 0.07, f"coverage {cov:.3f} far from w={w}"


def test_lines_move_up_with_w():
    X, y = _data()
    fits = fit_quantiles(X, y)
    x_mid = np.array([[5.0]])
    preds = [float(fit(x_mid)[0]) for _, fit in sorted(fits.items())]
    assert preds == sorted(preds), "predictions must be monotone in w"
    assert preds[-1] - preds[0] > 2.0  # heteroscedastic fan actually opens


def test_quantile_slopes_spread_with_heteroscedasticity():
    X, y = _data()
    fits = fit_quantiles(X, y, ws=(0.05, 0.95))
    # noise grows with x, so the 95% line must be steeper than the 5% line
    assert fits[0.95].theta[1] > fits[0.05].theta[1]


def test_callable_fit_and_shapes():
    X, y = _data(n=50)
    fit = fit_quantile(X, y, 0.5)
    assert isinstance(fit, QuantileFit)
    assert fit(X).shape == (50,)


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
