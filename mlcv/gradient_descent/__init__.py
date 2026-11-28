"""Gradient descent on a simple linear regression.

Fit ``y_hat = w * x + b`` to noisy synthetic data by minimising the mean
squared error (MSE) with full-batch gradient descent, then visualise the run
as a static matplotlib figure or as a pygame-ce animation.

Modules
-------
core
    Data, loss, gradient and the descent loop (NumPy only).
static
    :func:`plot_static`, the three-panel matplotlib figure.
animation
    :func:`animate`, the pygame-ce window.
_pygame_draw
    Generic pygame drawing helpers (viewport, text, axes).

Usage
-----
    python -m mlcv.gradient_descent                      # static figure
    python -m mlcv.gradient_descent --save gd.png        # save, don't show
    python -m mlcv.gradient_descent --mode animate       # pygame animation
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
from mlcv.gradient_descent.static import plot_static

__all__ = [
    "GDHistory",
    "animate",
    "least_squares_fit",
    "loss_window",
    "make_data",
    "mse_gradient",
    "mse_loss",
    "plot_static",
    "run_gradient_descent",
]
