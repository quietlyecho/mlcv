r"""Data, loss and the gradient-descent loop for simple linear regression.

The model is ``y_hat = beta1 * x + beta0``, or in matrix form
``y_hat = X beta`` with the design matrix ``X = [1, x]`` and
``beta = (beta0, beta1)^T``. The loss is the residual sum of squares (RSS).
Everything here is plain NumPy; the animation only reads its output.

Shapes: every array is 2-D, vectors included. Data ``x`` and ``y`` are
column vectors ``(n, 1)``; one ``beta`` is a column ``(2, 1)``, and several
are columns side by side, ``(2, g)``. Here shape like ``(n, )`` is being
avoided, because it tends to introduce bugs when used together with 2D arrays.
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
    """Trajectory of a gradient-descent run; column ``t`` is step ``t``.

    Attributes
    ----------
    beta : FloatArray
        Shape ``(2, n_steps + 1)``: ``beta0`` (row 0) and ``beta1`` (row 1)
        at steps ``0, 1, ..., n_steps``.
    grad : FloatArray
        Shape ``(2, n_steps + 1)``: the RSS gradient at each step.
    loss : FloatArray
        Shape ``(1, n_steps + 1)``: the RSS at each step.
    lr : float
        Learning rate used for the run.
    diverged : bool
        True if the run was cut short because the loss blew up.
    """

    beta: FloatArray
    grad: FloatArray
    loss: FloatArray
    lr: float
    diverged: bool = False

    @property
    def n_steps(self) -> int:
        """Number of update steps actually taken."""
        return self.beta.shape[1] - 1


def _check_data(x: FloatArray, y: FloatArray) -> None:
    n = x.shape[0]
    assert x.shape == (n, 1) and y.shape == (n, 1), (x.shape, y.shape)


def _check_betas(betas: FloatArray) -> None:
    assert betas.ndim == 2 and betas.shape[0] == 2, betas.shape


def _check_beta(beta: FloatArray) -> None:
    assert beta.shape == (2, 1), beta.shape


def make_data(
    n: int = 50,
    beta0: float = -1.0,
    beta1: float = 2.0,
    err_sd: float = 1.0,
    x_range: tuple[float, float] = (-2.0, 4.0),
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Sample points from ``y = beta1 * x + beta0 + N(0, err_sd^2)``.

    Parameters
    ----------
    n : int
        Number of data points.
    beta0, beta1 : float
        Intercept and slope of the true line.
    err_sd : float
        Standard deviation of the Gaussian noise added to ``y``.
    x_range : tuple of float
        ``x`` is drawn uniformly from this interval.
    seed : int
        Seed for the random generator.

    Returns
    -------
    x, y : FloatArray
        Column vectors of shape ``(n, 1)``.
    """
    rng = np.random.default_rng(seed)
    lo, hi = x_range
    x = rng.uniform(lo, hi, size=(n, 1))
    y = beta1 * x + beta0 + rng.normal(0.0, err_sd, size=(n, 1))
    return x, y


def design_matrix(x: FloatArray) -> FloatArray:
    """Design matrix ``X = [1, x]`` of shape ``(n, 2)``."""
    return np.concat([np.ones_like(x), x], axis=1)


def rss_loss(betas: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:
    r"""Residual sum of squares of the line for each column vector in ``betas``.

    This function is used by two callers:

    1. the gradient descent loop that passes one ``beta`` ``(2, 1)``
    2. the contour plot that passes its whole grid ``(2, g)`` at once

    The benefit of using this function in the contour plot is to save time.
    Getting loss values this way for the grid is much faster than making ``g``
    separate calls.

    Parameters
    ----------
    betas : FloatArray
        Shape ``(2, g)``: each column vector is a ``(beta0, beta1)^T``.
        Pass ``(2, 1)`` for a single line, or a whole grid at once.

        Examples of five ``(beta0, beta1)`` column vectors::

            [[ 1, 1.5, 1.2, 0.9, 0.5],
             [ 2,   5,   3, 2.1, 1.5]]

    x, y : FloatArray
        Data of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Shape ``(1, g)``: the RSS of each column.

    Notes
    -----
    .. math::

        \mathrm{RSS}(\beta) = \lVert X\beta - y \rVert^2
        = \beta^\top G \beta - 2 c^\top \beta + y^\top y,
        \qquad G = X^\top X, \; c = X^\top y.

    ``G`` and ``c`` cost ``O(n)`` once; each ``beta`` then costs ``O(1)``.
    """
    _check_data(x, y)
    _check_betas(betas)
    X = design_matrix(x)

    # Calculate Gram matrix here once, because it is used for every beta
    G = np.matmul(X.T, X)

    # Calculate `X^T y` for similar reasons (not sure if it has a name)
    c = np.matmul(X.T, y)

    # Didn't do ``np.matmul(betas.T, np.matmul(G, betas))`` because it would
    # produce lots of unneeded numbers, due to that ``betas`` here is of shape
    # (p, g), not (p, 1), which in turn is to support plotting contour map
    # for RSS; in below line we essentially produced
    #
    # ``[beta_1^T G beta_1, beta_2^T G beta_2, ... ]``
    quad = np.sum(betas * np.matmul(G, betas), axis=0, keepdims=True)
    out = quad - 2.0 * np.matmul(c.T, betas) + np.matmul(y.T, y)
    return out


def rss_gradient(beta: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:
    r"""Gradient of the RSS with respect to beta vector.

    Parameters
    ----------
    beta : FloatArray
        Shape ``(p, 1)``: the point ``beta^T`` at which the
        gradient is evaluated; p is the length of beta vectors.
    x, y : FloatArray
        Data of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Shape ``(2, 1)``: the gradient at ``beta``.

    Notes
    -----
    .. math::

        \nabla \mathrm{RSS}(\beta) = 2 X^\top (X\beta - y)
        = 2 (G\beta - c).
    """
    _check_data(x, y)
    _check_beta(beta)
    X = design_matrix(x)
    G = np.matmul(X.T, X)
    c = np.matmul(X.T, y)
    return 2.0 * (np.matmul(G, beta) - c)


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
        Data of shape ``(n, 1)``.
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
    The update is ``beta <- beta - lr * grad``.
    """
    beta = np.empty((2, n_steps + 1))
    grad = np.empty((2, n_steps + 1))
    loss = np.empty((1, n_steps + 1))
    beta[:, [0]] = [[beta0_init], [beta1_init]]
    end, diverged = n_steps + 1, False

    for t in range(n_steps + 1):
        b = beta[:, [t]]  # (2, 1)
        loss[:, [t]] = rss_loss(b, x, y)
        grad[:, [t]] = rss_gradient(b, x, y)
        if t > 0 and loss[0, t] > _DIVERGENCE_FACTOR * max(loss[0, 0], 1.0):
            end, diverged = t + 1, True
            break
        if t < n_steps:
            beta[:, [t + 1]] = b - lr * grad[:, [t]]

    return GDHistory(
        beta=beta[:, :end],
        grad=grad[:, :end],
        loss=loss[:, :end],
        lr=lr,
        diverged=diverged,
    )


def least_squares_fit(x: FloatArray, y: FloatArray) -> FloatArray:
    r"""Closed-form least-squares ``beta``, the RSS minimiser.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Shape ``(2, 1)``: ``(beta0*, beta1*)``.

    Notes
    -----
    Solves the normal equations :math:`X^\top X \beta = X^\top y` with
    ``np.linalg.solve`` rather than the textbook formula
    :math:`(X^\top X)^{-1} X^\top y`: solving is cheaper than forming the
    inverse and has stronger accuracy guarantees in general [1]_.

    References
    ----------
    .. [1] J. D. Cook, "Don't invert that matrix", 2010.
       https://www.johndcook.com/blog/2010/01/19/dont-invert-that-matrix/
    """
    _check_data(x, y)
    X = design_matrix(x)
    G = np.matmul(X.T, X)
    c = np.matmul(X.T, y)
    return np.linalg.solve(G, c)


def loss_window(
    x: FloatArray,
    y: FloatArray,
    history: GDHistory,
    pad: float = 0.2,
    aspect: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """``(beta0, beta1)`` window holding the path and the optimum.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n, 1)``.
    history : GDHistory
        Output of :func:`run_gradient_descent`.
    pad : float
        Margin on each side, as a fraction of the larger span.
    aspect : float
        Width / height of the panel the window is drawn in. The window
        gets the same shape, widened along the longer side.

    Returns
    -------
    beta0_range, beta1_range : tuple of float
        ``(low, high)`` limits whose lengths are in the ratio ``aspect``.

    Notes
    -----
    Matching the panel's shape gives both axes the same scale, which keeps
    the geometry honest: each gradient step is then visibly perpendicular
    to the contour lines.
    """
    # (2, T + 2): every beta on the path, then the least-squares beta.
    betas = np.concat([history.beta, least_squares_fit(x, y)], axis=1)
    lo = betas.min(axis=1, keepdims=True)  # (2, 1)
    hi = betas.max(axis=1, keepdims=True)
    mid = 0.5 * (lo + hi)
    half = 0.5 * max((hi - lo).max().item(), 1.0) * (1.0 + 2.0 * pad)
    half0, half1 = half * max(aspect, 1.0), half / min(aspect, 1.0)
    b0_mid, b1_mid = mid[0, 0].item(), mid[1, 0].item()
    return (b0_mid - half0, b0_mid + half0), (b1_mid - half1, b1_mid + half1)
