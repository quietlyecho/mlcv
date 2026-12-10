"""Data, loss and the gradient-descent loop for simple linear regression.

The model is ``y_hat = beta1 * x + beta0`` and the loss is the residual sum
of squares (RSS). Everything here is plain NumPy; the animation only reads
its output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# A run counts as diverged once its loss grows this many times past the
# starting loss (or past 1, if the start is already near zero).
_DIVERGENCE_FACTOR = 1e6


@dataclass(frozen=True)
class GDHistory:
    """Trajectory of a gradient-descent run.

    Attributes
    ----------
    beta0, beta1 : FloatArray
        Intercept and slope at steps ``0, 1, ..., n_steps``.
    loss : FloatArray
        RSS at each step.
    grad_beta0, grad_beta1 : FloatArray
        Gradient components evaluated at each step.
    lr : float
        Learning rate used for the run.
    diverged : bool
        True if the run was cut short because the loss blew up.
    """

    beta0: FloatArray
    beta1: FloatArray
    loss: FloatArray
    grad_beta0: FloatArray
    grad_beta1: FloatArray
    lr: float
    diverged: bool = False

    @property
    def n_steps(self) -> int:
        """Number of update steps actually taken."""
        return len(self.beta0) - 1


def make_data(
    n: int = 50,
    beta0: float = -1.0,
    beta1: float = 2.0,
    noise: float = 1.0,
    x_range: tuple[float, float] = (-2.0, 4.0),
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Sample points from ``y = beta1 * x + beta0 + N(0, noise^2)``.

    Parameters
    ----------
    n : int
        Number of data points.
    beta0, beta1 : float
        Intercept and slope of the true line.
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
    lo, hi = x_range
    x = rng.uniform(lo, hi, size=n)
    y = beta1 * x + beta0 + rng.normal(0.0, noise, size=n)
    return x, y


def rss_loss(
    beta0: float | FloatArray,
    beta1: float | FloatArray,
    x: FloatArray,
    y: FloatArray,
) -> FloatArray:
    """Residual sum of squares of the line ``beta1 * x + beta0``.

    ``beta0`` and ``beta1`` may be scalars or broadcastable arrays, so the
    whole loss surface can be evaluated on a grid in one call.

    Parameters
    ----------
    beta0, beta1 : float or FloatArray
        Intercept(s) and slope(s).
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    FloatArray
        Loss with the broadcast shape of ``beta0`` and ``beta1``.

    Notes
    -----
    Expanding ``sum((beta1 x + beta0 - y)^2)`` gives ``n`` times

    .. math::

        \\beta_1^2 \\overline{x^2} + 2\\beta_0\\beta_1\\bar{x} + \\beta_0^2
        - 2\\beta_1\\overline{xy} - 2\\beta_0\\bar{y} + \\overline{y^2},

    which needs only five sample moments and no ``(grid, n)`` temporary.
    """
    b0 = np.asarray(beta0, dtype=float)
    b1 = np.asarray(beta1, dtype=float)
    m_x, m_y = x.mean(), y.mean()
    m_xx, m_xy, m_yy = (x * x).mean(), (x * y).mean(), (y * y).mean()
    return len(x) * (
        b1 * b1 * m_xx
        + 2.0 * b0 * b1 * m_x
        + b0 * b0
        - 2.0 * b1 * m_xy
        - 2.0 * b0 * m_y
        + m_yy
    )


def rss_gradient(
    beta0: float, beta1: float, x: FloatArray, y: FloatArray
) -> tuple[float, float]:
    """Gradient of the RSS with respect to ``(beta0, beta1)``.

    Parameters
    ----------
    beta0, beta1 : float
        Current intercept and slope.
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    tuple of float
        ``(dL/dbeta0, dL/dbeta1) = (2 sum(r), 2 sum(r x))`` with residual
        ``r = beta1 x + beta0 - y``.
    """
    r = beta1 * x + beta0 - y
    return float(2.0 * np.sum(r)), float(2.0 * np.sum(r * x))


def run_gradient_descent(
    x: FloatArray,
    y: FloatArray,
    lr: float = 0.001,
    n_steps: int = 100,
    beta0_init: float = 4.0,
    beta1_init: float = -2.0,
) -> GDHistory:
    """Run full-batch gradient descent on the RSS.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
    lr : float
        Learning rate (step size).
    n_steps : int
        Number of update steps.
    beta0_init, beta1_init : float
        Starting intercept and slope.

    Returns
    -------
    GDHistory
        Parameters, loss and gradient at every step. If the loss blows up,
        the run stops there: ``diverged`` is True and the history is shorter
        than ``n_steps + 1``.

    Notes
    -----
    The RSS gradient grows with the number of points ``n``, so a stable
    learning rate shrinks like ``1 / n``.
    """
    beta0 = np.empty(n_steps + 1)
    beta1 = np.empty(n_steps + 1)
    loss = np.empty(n_steps + 1)
    grad0 = np.empty(n_steps + 1)
    grad1 = np.empty(n_steps + 1)
    beta0[0], beta1[0] = beta0_init, beta1_init
    end, diverged = n_steps + 1, False

    for t in range(n_steps + 1):
        loss[t] = rss_loss(beta0[t], beta1[t], x, y)
        grad0[t], grad1[t] = rss_gradient(beta0[t], beta1[t], x, y)
        if t > 0 and loss[t] > _DIVERGENCE_FACTOR * max(loss[0], 1.0):
            end, diverged = t + 1, True
            break
        if t < n_steps:
            beta0[t + 1] = beta0[t] - lr * grad0[t]
            beta1[t + 1] = beta1[t] - lr * grad1[t]

    return GDHistory(
        beta0=beta0[:end],
        beta1=beta1[:end],
        loss=loss[:end],
        grad_beta0=grad0[:end],
        grad_beta1=grad1[:end],
        lr=lr,
        diverged=diverged,
    )


def least_squares_fit(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    """Closed-form least-squares ``(beta0, beta1)``, the RSS minimiser.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    tuple of float
        ``(beta0*, beta1*)``: intercept, then slope.
    """
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def loss_window(
    x: FloatArray, y: FloatArray, history: GDHistory, pad: float = 0.2
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Square ``(beta0, beta1)`` window holding the path and the optimum.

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
    beta0_range, beta1_range : tuple of float
        ``(low, high)`` limits of equal length on both axes.

    Notes
    -----
    A square window plotted with equal aspect keeps the geometry honest:
    each gradient step is then visibly perpendicular to the contour lines.
    """
    b0_star, b1_star = least_squares_fit(x, y)
    b0s = np.append(history.beta0, b0_star)
    b1s = np.append(history.beta1, b1_star)
    b0_mid = 0.5 * (b0s.min() + b0s.max())
    b1_mid = 0.5 * (b1s.min() + b1s.max())
    half = 0.5 * max(np.ptp(b0s), np.ptp(b1s), 1.0) * (1.0 + 2.0 * pad)
    return (b0_mid - half, b0_mid + half), (b1_mid - half, b1_mid + half)
