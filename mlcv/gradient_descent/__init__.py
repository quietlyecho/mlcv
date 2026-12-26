"""Gradient descent on a simple linear regression.

Fit ``y_hat = beta1 * x + beta0`` to noisy synthetic data by minimising the
residual sum of squares (RSS) with full-batch gradient descent, and play the
run in an interactive pygame-ce window.

Modules
-------
core
    Data, loss, gradient and the descent loop (NumPy only).
scene
    The three plot panels: data, RSS contours, RSS per step.
animation
    :func:`animate`: the window, its settings column and event loop.
cli
    Options for the ``mlcv gd`` subcommand.
_pygame_draw
    Generic pygame drawing helpers (viewport, text, axes, colormap).
_pygame_widgets
    Generic pygame widgets (number field, button).

Usage
-----
    mlcv gd                         # default run
    mlcv gd --interval 0.5          # slower playback
    mlcv gd --lr 0.004              # near the edge of stability
"""

from mlcv.gradient_descent.animation import animate
from mlcv.gradient_descent.core import (
    GDHistory,
    least_squares_fit,
    loss_window,
    make_data,
    rss_gradient,
    rss_loss,
    run_gradient_descent,
)

__all__ = [
    "GDHistory",
    "animate",
    "least_squares_fit",
    "loss_window",
    "make_data",
    "rss_gradient",
    "rss_loss",
    "run_gradient_descent",
]
