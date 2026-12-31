"""Fitting a logistic regression with two inputs.

Fit ``P(y = 1) = sigmoid(beta0 + beta1 * x1 + beta2 * x2)`` to synthetic
two-class data by maximising the log-likelihood with full-batch gradient
ascent, and play the run in an interactive pygame-ce window.

Modules
-------
core
    Data, log-likelihood, gradient, the ascent loop, the maximum-likelihood
    fit and the ROC curve (NumPy only).
scene
    The plots: data and boundary, log-likelihood slice, log-likelihood per
    step, ROC curve.
animation
    :func:`animate`: opens the window.
cli
    Options for the ``mlcv logreg`` subcommand.

The window, drawing helpers and widgets are shared with the other concepts;
see ``_pygame_app``, ``_pygame_draw``, ``_pygame_widgets`` and ``_geometry``
in ``mlcv/``.

Usage
-----
    mlcv logreg                     # default run
    mlcv logreg --interval 0.5      # slower playback
    mlcv logreg --lr 0.1            # too large: the cost jumps around
"""

from mlcv.logistic_regression.animation import animate
from mlcv.logistic_regression.core import (
    LogRegHistory,
    area_under_curve,
    log_likelihood,
    log_likelihood_gradient,
    make_data,
    max_likelihood_fit,
    roc_curve,
    run_gradient_ascent,
)

__all__ = [
    "LogRegHistory",
    "animate",
    "area_under_curve",
    "log_likelihood",
    "log_likelihood_gradient",
    "make_data",
    "max_likelihood_fit",
    "roc_curve",
    "run_gradient_ascent",
]
