"""The ``mlcv gd`` window.

Its behaviour and layout (states, keys, settings column) are those of
:class:`mlcv._pygame_app.StepApp`; this module adds the gradient-descent
run and its plots.
"""

from __future__ import annotations

from mlcv._pygame_app import StepApp, run_window
from mlcv.gradient_descent.core import FloatArray, run_gradient_descent
from mlcv.gradient_descent.scene import Scene


class _App(StepApp):
    """State, widgets and drawing for one ``mlcv gd`` window."""

    HEADING = "Gradient Descent with Linear Regression"

    def __init__(
        self,
        x: FloatArray,
        y: FloatArray,
        true_beta: tuple[float, float],
        beta0_init: float,
        beta1_init: float,
        n_steps: int,
        lr: float,
        interval: float,
    ) -> None:
        self.x, self.y = x, y
        super().__init__(
            true_beta, (beta0_init, beta1_init), n_steps, lr, interval
        )

    def _rebuild(self) -> None:
        """Re-run gradient descent with the current settings."""
        f = self.fields
        self.history = run_gradient_descent(
            self.x,
            self.y,
            lr=f["lr"].value,
            n_steps=int(f["steps"].value),
            beta0_init=f["beta0"].value,
            beta1_init=f["beta1"].value,
        )
        self.scene = Scene(
            self.x, self.y, self.history, self.true_beta, self.fonts
        )

    def _cost(self) -> float:
        return self.history.loss[0, self.step]

    def _alert(self) -> bool:
        return self.history.diverged


def animate(
    x: FloatArray,
    y: FloatArray,
    true_beta: tuple[float, float],
    beta0_init: float = 4.0,
    beta1_init: float = -2.0,
    n_steps: int = 100,
    lr: float = 0.001,
    interval: float = 0.1,
) -> None:
    """Open the gradient-descent window and run its event loop.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n, 1)``.
    true_beta : tuple of float
        ``(beta0, beta1)`` of the line the data was drawn from.
    beta0_init, beta1_init : float
        Starting intercept and slope; editable in the window before start.
    n_steps : int
        Number of gradient-descent updates.
    lr : float
        Learning rate.
    interval : float
        Seconds between drawn steps.
    """
    run_window(
        lambda: _App(
            x, y, true_beta, beta0_init, beta1_init, n_steps, lr, interval
        ),
        caption="mlcv gd: gradient descent",
    )
