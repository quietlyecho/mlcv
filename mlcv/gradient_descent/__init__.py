"""Gradient descent on a simple linear regression.

Fit ``y_hat = w * x + b`` to noisy synthetic data by minimising the mean
squared error (MSE) with full-batch gradient descent, then play the run as a
pygame-ce animation.

Modules
-------
core
    Data, loss, gradient and the descent loop (NumPy only).
animation
    :func:`animate`, the pygame-ce window.
_pygame_draw
    Generic pygame drawing helpers (viewport, text, axes).

Usage
-----
    python -m mlcv.gradient_descent                      # default run
    python -m mlcv.gradient_descent --speed 20           # faster playback
    python -m mlcv.gradient_descent --lr 0.22            # near the edge
"""

from mlcv.gradient_descent.animation import animate
from mlcv.gradient_descent.core import (
    GDHistory,
    least_squares_fit,
    loss_window,
    make_data,
    mse_gradient,
    mse_loss,
    run_gradient_descent,
)

__all__ = [
    "GDHistory",
    "animate",
    "least_squares_fit",
    "loss_window",
    "make_data",
    "mse_gradient",
    "mse_loss",
    "run_gradient_descent",
]
