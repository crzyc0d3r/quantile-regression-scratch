"""Fit five quantile lines on heteroscedastic data and plot the fan chart.

Generates data whose noise grows with x (exactly the setting where a single
mean line is least informative), fits w in {0.05, 0.25, 0.5, 0.75, 0.95},
prints an empirical coverage table, and saves ``quantiles.png``.
"""
from __future__ import annotations

import numpy as np

from quantile_regression import coverage, fit_quantiles, pinball_loss

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def make_data(n: int = 400, seed: int = 7):
    """y = 2x + 1 + eps, with noise that widens as x grows."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, size=n)
    noise_scale = 0.5 + 0.35 * x  # heteroscedastic: spread grows with x
    y = 2.0 * x + 1.0 + rng.normal(0.0, noise_scale)
    return x.reshape(-1, 1), y


def main() -> None:
    X, y = make_data()
    fits = fit_quantiles(X, y, QUANTILES)

    print("quantile w | intercept | slope  | pinball loss | coverage (target)")
    print("-" * 66)
    for w, fit in fits.items():
        cov = coverage(fit, X, y)
        print(f"   {w:4.2f}    |  {fit.theta[0]:7.3f}  | {fit.theta[1]:5.3f}  |"
              f"    {fit.loss:6.4f}    |  {cov:5.3f}  ({w:.2f})")

    print("\nAs w increases the fitted line moves upward toward higher")
    print("quantiles — that sweep is the conditional distribution of y|x.")

    median = fits[0.5]
    mean_line = np.polyfit(X.ravel(), y, deg=1)  # OLS for contrast
    mean_pred = np.polyval(mean_line, X.ravel())
    print(f"\npinball(w=0.5) of the median fit: "
          f"{pinball_loss(y, median(X), 0.5):.4f}")
    print(f"pinball(w=0.5) of the OLS line:   "
          f"{pinball_loss(y, mean_pred, 0.5):.4f}  (never better)")

    _plot(X, y, fits)


def _plot(X: np.ndarray, y: np.ndarray, fits: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless-safe
    import matplotlib.pyplot as plt

    xs = np.linspace(float(X.min()), float(X.max()), 100).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(X.ravel(), y, s=12, alpha=0.35, color="#4477aa",
               label="data (noise grows with x)")
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(fits)))
    for color, (w, fit) in zip(colors, sorted(fits.items())):
        ax.plot(xs.ravel(), fit(xs), lw=2, color=color, label=f"w = {w:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Quantile regression: the fitted line rises with w")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig("quantiles.png", dpi=140)
    print("\nSaved plot to quantiles.png")


if __name__ == "__main__":
    main()
