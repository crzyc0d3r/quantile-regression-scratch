"""Quantile regression from scratch: pinball loss + scipy.optimize.minimize.

Ordinary least squares estimates the conditional *mean* of y given x. Many
questions need a conditional *quantile* instead: "what does the 90th
percentile of delivery time look like as load grows?" Quantile regression
answers those by swapping the squared error for the pinball (quantile) loss.

For a target quantile ``w`` in (0, 1) and residual r = y - y_hat:

    loss_w(r) = w * r        if r >= 0   (under-prediction)
              = (w - 1) * r  if r <  0   (over-prediction)

The asymmetry is the whole trick. With w = 0.9, under-predictions cost 9x
more than over-predictions, so the fitted line rises until only ~10% of
points sit above it. As w increases, the optimal line moves upward toward
higher quantiles — sweeping w traces out the conditional distribution.

Optimal weights come from ``scipy.optimize.minimize``. Nelder-Mead is used
by default because the pinball loss has kinks (it is piecewise linear in the
residual), which gradient-based methods dislike.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, w: float) -> float:
    """Mean pinball loss at quantile level ``w``.

    Equivalent piecewise form: max(w * r, (w - 1) * r) for r = y_true - y_pred.
    """
    if not 0.0 < w < 1.0:
        raise ValueError("quantile level w must be strictly between 0 and 1")
    residual = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(w * residual, (w - 1.0) * residual)))


def predict(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Linear model: theta[0] is the intercept, theta[1:] the slopes."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return theta[0] + X @ np.asarray(theta[1:], dtype=float)


@dataclass
class QuantileFit:
    w: float
    theta: np.ndarray  # [intercept, slope_1, ..., slope_d]
    loss: float
    converged: bool

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return predict(self.theta, X)


def fit_quantile(
    X: np.ndarray,
    y: np.ndarray,
    w: float,
    theta0: np.ndarray | None = None,
    method: str = "Nelder-Mead",
) -> QuantileFit:
    """Fit one linear quantile regression by minimizing the pinball loss.

    Args:
        X: (n, d) or (n,) feature matrix.
        y: (n,) targets.
        w: quantile level in (0, 1); the objective's asymmetry knob.
        theta0: optional warm start [intercept, slopes...]; defaults to the
            least-squares solution, which speeds up convergence.
        method: any scipy.optimize.minimize method; the default handles the
            kinked (non-smooth) objective robustly for small dimensions.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] == 1 and X.shape[1] > 1:
        X = X.T  # accept 1-D inputs gracefully
    y = np.asarray(y, dtype=float)
    n_params = X.shape[1] + 1

    if theta0 is None:
        design = np.column_stack([np.ones(len(y)), X])
        theta0, *_ = np.linalg.lstsq(design, y, rcond=None)

    def objective(theta: np.ndarray) -> float:
        return pinball_loss(y, predict(theta, X), w)

    result = minimize(
        objective,
        np.asarray(theta0, dtype=float),
        method=method,
        options={"maxiter": 20_000, "xatol": 1e-8, "fatol": 1e-10}
        if method == "Nelder-Mead"
        else None,
    )
    theta = np.asarray(result.x, dtype=float)
    assert theta.shape == (n_params,)
    return QuantileFit(w=w, theta=theta, loss=float(result.fun),
                       converged=bool(result.success))


def fit_quantiles(
    X: np.ndarray,
    y: np.ndarray,
    ws: tuple = (0.05, 0.25, 0.5, 0.75, 0.95),
) -> dict:
    """Fit one line per quantile level; returns {w: QuantileFit}."""
    return {w: fit_quantile(X, y, w) for w in ws}


def coverage(fit: QuantileFit, X: np.ndarray, y: np.ndarray) -> float:
    """Empirical share of points at or below the fitted quantile line.

    For a well-fit quantile regression this should be close to ``fit.w`` —
    the property that makes the pinball loss "proper" for quantiles.
    """
    return float(np.mean(np.asarray(y, dtype=float) <= fit(X)))
