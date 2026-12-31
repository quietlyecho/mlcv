"""The ``mlcv logreg`` window.

Its behaviour and layout (states, keys, settings column) are those of
:class:`mlcv._pygame_app.StepApp`; this module adds the logistic-regression
run, its plots and a box for the ROC curve (p2.e) below the settings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlcv._pygame_app import COLS, LEFT, RIGHT, StepApp, run_window
from mlcv._pygame_draw import GRID, PANEL, TEXT, draw_text
from mlcv.logistic_regression.core import FloatArray, run_gradient_ascent
from mlcv.logistic_regression.scene import Scene

if TYPE_CHECKING:
    import pygame

# p2.e is not on the "Interfaces" slide: it fills the free space below p2.d
# and ends level with p1 and p4.
_ROC_BOX = (LEFT, 577, RIGHT - LEFT, 119)
_ROC_TITLE_TOP = 583
_AUC_TOP = 630


class _App(StepApp):
    """State, widgets and drawing for one ``mlcv logreg`` window."""

    HEADING = "Fitting Logistic Regression"
    # A third β row in the same box as gd's two, so the rows sit closer.
    PARAMETERS_TOP = 152
    BETA_TOPS = (184, 207, 230)
    STEP_TOP, COST_TOP = 507, 536  # apart, as the cost's label has 2 lines
    COST_LABEL = ("Cost function value", "(log-likelihood)")

    def __init__(
        self,
        x: FloatArray,
        y: FloatArray,
        true_beta: tuple[float, float, float],
        beta_init: tuple[float, float, float],
        n_steps: int,
        lr: float,
        interval: float,
    ) -> None:
        self.x, self.y = x, y
        super().__init__(true_beta, beta_init, n_steps, lr, interval)

    def _rebuild(self) -> None:
        """Re-run gradient ascent with the current settings."""
        f = self.fields
        self.history = run_gradient_ascent(
            self.x,
            self.y,
            lr=f["lr"].value,
            n_steps=int(f["steps"].value),
            beta_init=(f["beta0"].value, f["beta1"].value, f["beta2"].value),
        )
        self.scene = Scene(
            self.x, self.y, self.history, self.true_beta, self.fonts
        )

    def _cost(self) -> float:
        return self.history.log_lik[0, self.step]

    def _draw_settings(self, surface: pygame.Surface) -> None:
        """The shared settings column, then the ROC box (p2.e) below it."""
        import pygame

        super()._draw_settings(surface)
        pygame.draw.rect(surface, PANEL, _ROC_BOX, border_radius=4)
        pygame.draw.rect(surface, GRID, _ROC_BOX, width=1, border_radius=4)
        draw_text(
            surface, "ROC curve", (COLS["true"], _ROC_TITLE_TOP),
            self.fonts.small, TEXT,
        )
        self.scene.draw_roc(surface)
        self._column_header(surface, "current", _AUC_TOP, "AUC")
        auc = self.scene.auc
        self._live_cell(
            surface, "current", _AUC_TOP, "n/a" if auc is None else f"{auc:.3f}"
        )


def animate(
    x: FloatArray,
    y: FloatArray,
    true_beta: tuple[float, float, float],
    beta_init: tuple[float, float, float] = (-2.0, -1.0, -1.0),
    n_steps: int = 100,
    lr: float = 0.003,
    interval: float = 0.1,
) -> None:
    """Open the logistic-regression window and run its event loop.

    Parameters
    ----------
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes, 0.0 or 1.0, of shape ``(n, 1)``.
    true_beta : tuple of float
        ``(beta0, beta1, beta2)`` the data was drawn from.
    beta_init : tuple of float
        Starting values, in the same order; editable in the window before
        start.
    n_steps : int
        Number of gradient-ascent updates.
    lr : float
        Learning rate.
    interval : float
        Seconds between drawn steps.
    """
    run_window(
        lambda: _App(x, y, true_beta, beta_init, n_steps, lr, interval),
        caption="mlcv logreg: logistic regression",
    )
