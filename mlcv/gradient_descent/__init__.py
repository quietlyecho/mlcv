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
    :func:`animate`: opens the window.
cli
    Options for the ``mlcv gd`` subcommand.

Shared with the other concepts, in ``mlcv/``:

_pygame_app
    The window itself: settings column, states, keys and event loop.
_pygame_draw
    Pygame drawing helpers (viewport, text, axes, colormap).
_pygame_widgets
    Pygame widgets (number field, button).
_geometry
    Limits of a plot window with equal scales (NumPy only).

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
