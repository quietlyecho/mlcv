"""Data, loss and the gradient-descent loop for simple linear regression.

Everything here is plain NumPy; the plotting modules only read its output.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# A loss above this is treated as divergence and the run is cut short.
_DIVERGENCE_LOSS = 1e8


@dataclass(frozen=True)
class GDHistory:
    """Trajectory of a gradient-descent run.

    Attributes
    ----------
    w, b : FloatArray
        Slope and intercept at steps ``0, 1, ..., n_steps``.
    loss : FloatArray
        MSE at each step.
    grad_w, grad_b : FloatArray
        Gradient components evaluated at each step.
    lr : float
        Learning rate used for the run.
    """

    w: FloatArray
    b: FloatArray
    loss: FloatArray
    grad_w: FloatArray
    grad_b: FloatArray
    lr: float

    @property
    def n_steps(self) -> int:
        """Number of update steps actually taken."""
        return len(self.w) - 1


def make_data(
    n: int = 50,
    slope: float = 2.0,
    intercept: float = -1.0,
    noise: float = 1.0,
    x_range: tuple[float, float] = (-2.0, 4.0),
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Sample points from ``y = slope * x + intercept + N(0, noise^2)``.

    Parameters
    ----------
    n : int
        Number of points.
    slope, intercept : float
        Parameters of the true line.
    noise : float
        Standard deviation of the Gaussian noise added to ``y``.
    x_range : tuple of float
        ``x`` is drawn uniformly from this interval.
    seed : int
        Seed for the random generator.

    Returns
    -------
    x, y : FloatArray
        Arrays of shape ``(n,)``.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(*x_range, size=n)
    y = slope * x + intercept + rng.normal(0.0, noise, size=n)
    return x, y


def mse_loss(
    w: float | FloatArray,
    b: float | FloatArray,
    x: FloatArray,
    y: FloatArray,
) -> FloatArray:
    """Mean squared error of the line ``w * x + b``.

    ``w`` and ``b`` may be scalars or broadcastable arrays, so the whole loss
    surface can be evaluated on a grid in one call.

    Parameters
    ----------
    w, b : float or FloatArray
        Slope(s) and intercept(s).
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    FloatArray
        Loss with the broadcast shape of ``w`` and ``b``.

    Notes
    -----
    Expanding ``mean((w x + b - y)^2)`` gives

    .. math::

        w^2 \\overline{x^2} + 2wb\\,\\bar{x} + b^2
        - 2w\\,\\overline{xy} - 2b\\,\\bar{y} + \\overline{y^2},

    which needs only five sample moments and no ``(grid, n)`` temporary.
    """
    w = np.asarray(w, dtype=float)
    b = np.asarray(b, dtype=float)
    m_x, m_y = x.mean(), y.mean()
    m_xx, m_xy, m_yy = (x * x).mean(), (x * y).mean(), (y * y).mean()
    return (
        w * w * m_xx
        + 2.0 * w * b * m_x
        + b * b
        - 2.0 * w * m_xy
        - 2.0 * b * m_y
        + m_yy
    )


def mse_gradient(
    w: float, b: float, x: FloatArray, y: FloatArray
) -> tuple[float, float]:
    """Gradient of the MSE with respect to ``(w, b)``.

    Parameters
    ----------
    w, b : float
        Current slope and intercept.
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    tuple of float
        ``(dL/dw, dL/db) = (2 mean(r x), 2 mean(r))`` with residual
        ``r = w x + b - y``.
    """
    r = w * x + b - y
    return float(2.0 * np.mean(r * x)), float(2.0 * np.mean(r))


def run_gradient_descent(
    x: FloatArray,
    y: FloatArray,
    lr: float = 0.05,
    n_steps: int = 100,
    w0: float = -2.0,
    b0: float = 4.0,
) -> GDHistory:
    """Run full-batch gradient descent on the MSE.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
    lr : float
        Learning rate (step size).
    n_steps : int
        Number of update steps.
    w0, b0 : float
        Starting slope and intercept.

    Returns
    -------
    GDHistory
        Parameters, loss and gradient at every step. Shorter than
        ``n_steps + 1`` if the run diverged.

    Warns
    -----
    RuntimeWarning
        If the loss exceeds an internal threshold, i.e. the run diverged.
    """
    w = np.empty(n_steps + 1)
    b = np.empty(n_steps + 1)
    loss = np.empty(n_steps + 1)
    grad_w = np.empty(n_steps + 1)
    grad_b = np.empty(n_steps + 1)
    w[0], b[0] = w0, b0
    end = n_steps + 1

    for t in range(n_steps + 1):
        loss[t] = mse_loss(w[t], b[t], x, y)
        grad_w[t], grad_b[t] = mse_gradient(w[t], b[t], x, y)
        if loss[t] > _DIVERGENCE_LOSS:
            warnings.warn(
                f"Gradient descent diverged at step {t} (lr={lr}); "
                "try a smaller learning rate.",
                RuntimeWarning,
                stacklevel=2,
            )
            end = t + 1
            break
        if t < n_steps:
            w[t + 1] = w[t] - lr * grad_w[t]
            b[t + 1] = b[t] - lr * grad_b[t]

    return GDHistory(
        w=w[:end],
        b=b[:end],
        loss=loss[:end],
        grad_w=grad_w[:end],
        grad_b=grad_b[:end],
        lr=lr,
    )


def least_squares_fit(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    """Closed-form least-squares ``(slope, intercept)``, the MSE minimiser.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    tuple of float
        ``(w*, b*)``.
    """
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(slope), float(intercept)


def loss_window(
    x: FloatArray, y: FloatArray, history: GDHistory, pad: float = 0.2
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Square ``(w, b)`` window holding the descent path and the optimum.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
    history : GDHistory
        Output of :func:`run_gradient_descent`.
    pad : float
        Margin on each side, as a fraction of the larger span.

    Returns
    -------
    w_range, b_range : tuple of float
        ``(low, high)`` limits of equal length on both axes.

    Notes
    -----
    A square window plotted with equal aspect keeps the geometry honest:
    each gradient step is then visibly perpendicular to the contour lines.
    """
    w_star, b_star = least_squares_fit(x, y)
    ws = np.append(history.w, w_star)
    bs = np.append(history.b, b_star)
    w_mid = 0.5 * (ws.min() + ws.max())
    b_mid = 0.5 * (bs.min() + bs.max())
    half = 0.5 * max(np.ptp(ws), np.ptp(bs), 1.0) * (1.0 + 2.0 * pad)
    return (w_mid - half, w_mid + half), (b_mid - half, b_mid + half)
