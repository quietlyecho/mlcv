r"""Data, log-likelihood and the fitting loop for logistic regression.

The model is ``P(y = 1) = sigmoid(beta0 + beta1 * x1 + beta2 * x2)``, or in
matrix form ``p = sigmoid(X beta)`` with the design matrix ``X = [1, x1, x2]``
and ``beta = (beta0, beta1, beta2)^T``. The fit maximises the log-likelihood
by gradient ascent, which is the same as gradient descent on its negative.
Everything here is plain NumPy; the animation only reads its output.

Shapes: every array is 2-D, vectors included. Data ``x`` is ``(n, 2)`` and
``y``, of zeros and ones, is a column ``(n, 1)``; one ``beta`` is a column
``(3, 1)``, and several are columns side by side, ``(3, g)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LogRegHistory:
    """Trajectory of a gradient-ascent run; column ``t`` is step ``t``.

    Attributes
    ----------
    beta : FloatArray
        Shape ``(3, n_steps + 1)``: ``beta0``, ``beta1`` and ``beta2`` (rows)
        at steps ``0, 1, ..., n_steps``.
    log_lik : FloatArray
        Shape ``(1, n_steps + 1)``: the log-likelihood at each step.
    """

    beta: FloatArray
    log_lik: FloatArray

    @property
    def n_steps(self) -> int:
        """Number of update steps taken."""
        return self.beta.shape[1] - 1


def _check_data(x: FloatArray, y: FloatArray) -> None:
    n = x.shape[0]
    assert x.shape == (n, 2) and y.shape == (n, 1), (x.shape, y.shape)


def _check_betas(betas: FloatArray) -> None:
    assert betas.ndim == 2 and betas.shape[0] == 3, betas.shape


def sigmoid(z: FloatArray) -> FloatArray:
    r"""Logistic function :math:`1 / (1 + e^{-z})`, for any size of ``z``.

    Notes
    -----
    ``logaddexp(0, -z)`` is :math:`\log(1 + e^{-z})` computed without
    overflow, where the plain formula overflows for ``z`` below about -700.
    """
    return np.exp(-np.logaddexp(0.0, -z))


def design_matrix(x: FloatArray) -> FloatArray:
    """Design matrix ``X = [1, x1, x2]`` of shape ``(n, 3)``."""
    return np.concat([np.ones((x.shape[0], 1)), x], axis=1)


def make_data(
    n: int = 100,
    beta0: float = 0.5,
    beta1: float = 1.5,
    beta2: float = -1.5,
    x_range: tuple[float, float] = (-3.0, 3.0),
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Sample points whose class is 1 with probability ``sigmoid(X beta)``.

    Parameters
    ----------
    n : int
        Number of data points.
    beta0, beta1, beta2 : float
        True intercept and coefficients of ``x1`` and ``x2``.
    x_range : tuple of float
        ``x1`` and ``x2`` are drawn uniformly from this interval.
    seed : int
        Seed for the random generator.

    Returns
    -------
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes, 0.0 or 1.0, of shape ``(n, 1)``.
    """
    rng = np.random.default_rng(seed)
    lo, hi = x_range
    x = rng.uniform(lo, hi, size=(n, 2))
    beta = np.array([[beta0], [beta1], [beta2]])
    p = sigmoid(np.matmul(design_matrix(x), beta))
    y = (rng.uniform(size=(n, 1)) < p).astype(np.float64)
    return x, y


def log_likelihood(
    betas: FloatArray, x: FloatArray, y: FloatArray
) -> FloatArray:
    r"""Log-likelihood of the data for each column vector in ``betas``.

    Like ``rss_loss`` in the gradient-descent concept, it takes one ``beta``
    ``(3, 1)`` from the fitting loop, or a whole grid ``(3, g)`` from the
    contour plot, which is much faster than ``g`` separate calls.

    Parameters
    ----------
    betas : FloatArray
        Shape ``(3, g)``: each column is a ``(beta0, beta1, beta2)^T``.
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Shape ``(1, g)``: the log-likelihood of each column; never above 0.

    Notes
    -----
    With :math:`p_i = \sigma(x_i^\top \beta)`, the textbook form is

    .. math::

        \ell(\beta) = \sum_i y_i \log p_i + (1 - y_i) \log(1 - p_i).

    Since :math:`1 - \sigma(z) = \sigma(-z)`, each term is the log-sigmoid
    of :math:`\pm z_i`, with + for class 1 and - for class 0:

    .. math::

        \ell(\beta) = -\sum_i \log(1 + e^{-s_i z_i}),
        \qquad z = X\beta, \; s = 2y - 1.

    This form never takes the log of a probability rounded to 0.
    """
    _check_data(x, y)
    _check_betas(betas)
    Z = np.matmul(design_matrix(x), betas)  # (n, g)
    s = 2.0 * y - 1.0  # (n, 1): +1 for class 1, -1 for class 0
    # "0.0 -" rather than "-": a perfect fit gives 0, not -0.
    return 0.0 - np.sum(np.logaddexp(0.0, -s * Z), axis=0, keepdims=True)


def log_likelihood_gradient(
    beta: FloatArray, x: FloatArray, y: FloatArray
) -> FloatArray:
    r"""Gradient of the log-likelihood with respect to ``beta``.

    Parameters
    ----------
    beta : FloatArray
        Shape ``(3, 1)``: the point at which the gradient is evaluated.
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Shape ``(3, 1)``: the gradient at ``beta``.

    Notes
    -----
    .. math::

        \nabla \ell(\beta) = X^\top (y - p), \qquad p = \sigma(X\beta).
    """
    _check_data(x, y)
    assert beta.shape == (3, 1), beta.shape
    X = design_matrix(x)
    return np.matmul(X.T, y - sigmoid(np.matmul(X, beta)))


def run_gradient_ascent(
    x: FloatArray,
    y: FloatArray,
    lr: float = 0.003,
    n_steps: int = 100,
    beta_init: tuple[float, float, float] = (-2.0, -1.0, -1.0),
) -> LogRegHistory:
    """Run full-batch gradient ascent on the log-likelihood.

    Parameters
    ----------
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes of shape ``(n, 1)``.
    lr : float
        Learning rate (step size).
    n_steps : int
        Number of update steps.
    beta_init : tuple of float
        Starting ``(beta0, beta1, beta2)``.

    Returns
    -------
    LogRegHistory
        Parameters and log-likelihood at every step.

    Notes
    -----
    The update is ``beta <- beta + lr * gradient``.

    Unlike RSS, no learning rate makes this blow up: every ``y - p`` is
    between -1 and 1, so the gradient is bounded, and ``beta`` moves at most
    a fixed distance per step. If the rate is too large, the log-likelihood
    jumps up and down instead of settling.
    """
    beta = np.empty((3, n_steps + 1))
    log_lik = np.empty((1, n_steps + 1))
    beta[:, [0]] = np.array([beta_init]).T
    for t in range(n_steps + 1):
        b = beta[:, [t]]  # (3, 1)
        log_lik[:, [t]] = log_likelihood(b, x, y)
        if t < n_steps:
            grad = log_likelihood_gradient(b, x, y)
            beta[:, [t + 1]] = b + lr * grad
    return LogRegHistory(beta=beta, log_lik=log_lik)


def max_likelihood_fit(
    x: FloatArray, y: FloatArray, max_iter: int = 50
) -> FloatArray | None:
    r"""Maximum-likelihood ``beta`` by Newton's method, if there is one.

    Parameters
    ----------
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes of shape ``(n, 1)``.
    max_iter : int
        Give up after this many iterations; about 8 are usual.

    Returns
    -------
    FloatArray or None
        Shape ``(3, 1)``. None if a straight line separates the two classes
        perfectly (or there is only one class): making ``beta`` longer then
        always raises the likelihood, so no finite maximum exists.

    Notes
    -----
    There is no closed form as in least squares. Newton's method solves

    .. math::

        (X^\top W X) \, \delta = X^\top (y - p),
        \qquad W = \mathrm{diag}(p_i (1 - p_i)),

    and moves by :math:`\delta` until it stops changing.
    """
    _check_data(x, y)
    X = design_matrix(x)
    s = 2.0 * y - 1.0
    beta = np.zeros((3, 1))
    for _ in range(max_iter):
        z = np.matmul(X, beta)
        if np.min(s * z) > 0.0:  # every point on its own side of the line
            return None
        p = sigmoid(z)
        information = np.matmul(X.T, p * (1.0 - p) * X)  # X^T W X
        try:
            delta = np.linalg.solve(information, np.matmul(X.T, y - p))
        except np.linalg.LinAlgError:  # e.g. fewer than 3 points
            return None
        beta = beta + delta
        if np.linalg.norm(delta) <= 1e-10 * (1.0 + np.linalg.norm(beta)):
            return beta
    return None


def roc_curve(score: FloatArray, y: FloatArray) -> FloatArray | None:
    """Points of the receiver operating characteristic (ROC) curve.

    Parameters
    ----------
    score : FloatArray
        Shape ``(n, 1)``: higher means more likely class 1. Only the order
        matters, so ``X beta`` gives the same curve as ``sigmoid(X beta)``.
    y : FloatArray
        Classes of shape ``(n, 1)``.

    Returns
    -------
    FloatArray or None
        Shape ``(2, k)``: false positive rate (row 0) and true positive rate
        (row 1) as the threshold falls, from ``(0, 0)`` to ``(1, 1)``. None
        if ``y`` holds only one class, as one of the rates is undefined.
    """
    n_pos = np.sum(y).item()
    n_neg = y.shape[0] - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-score, axis=0)
    score = np.take_along_axis(score, order, axis=0)
    y = np.take_along_axis(y, order, axis=0)
    tpr = np.cumsum(y, axis=0) / n_pos
    fpr = np.cumsum(1.0 - y, axis=0) / n_neg
    # Points with equal scores pass the threshold together, so only the last
    # of each such group is a point on the curve.
    is_last = np.concat([score[1:] != score[:-1], [[True]]], axis=0)
    rates = np.concat([fpr, tpr], axis=1)[np.nonzero(is_last)[0], :].T
    return np.concat([np.zeros((2, 1)), rates], axis=1)


def area_under_curve(roc: FloatArray) -> float:
    """Area under a ROC curve (AUC), by the trapezoid rule.

    Parameters
    ----------
    roc : FloatArray
        Shape ``(2, k)``, from :func:`roc_curve`.

    Returns
    -------
    float
        1 for a perfect ranking, 0.5 for a random one.
    """
    fpr, tpr = roc[[0], :], roc[[1], :]
    widths = np.diff(fpr, axis=1)
    heights = 0.5 * (tpr[:, 1:] + tpr[:, :-1])
    return np.matmul(widths, heights.T).item()
