"""The ``mlcv gd`` window: plot panels, settings column and event loop.

The window opens paused in a *ready* state, where the initial β0/β1, the
number of steps, the learning rate and the time between steps can be edited.
Clicking Start runs gradient descent; ``p`` pauses and resumes. While paused
mid-run only the time between steps can change, and it applies on resume.
"""

from __future__ import annotations

import os
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

from mlcv.gradient_descent._pygame_draw import (
    BG,
    ERROR,
    MUTED,
    TEXT,
    WINDOW,
    Fonts,
    draw_text,
    wrap_text,
)
from mlcv.gradient_descent._pygame_widgets import Button, NumberField
from mlcv.gradient_descent.core import FloatArray, run_gradient_descent
from mlcv.gradient_descent.scene import ESTIMATE, MINIMUM, TRUE, Scene

if TYPE_CHECKING:
    import pygame

# Settings column geometry.
_LEFT = 1000
_RIGHT = 1256
_COLS = {"true": 1040, "init": 1114, "current": 1188}  # cell left edges
_CELL_W, _CELL_H = 68, 28
_ROWS = {"beta0": 90, "beta1": 126}  # cell top edges
_FIELD_X, _FIELD_W = 1160, 96


class _State(Enum):
    READY = auto()  # before Start: everything editable
    RUNNING = auto()
    PAUSED = auto()  # mid-run: only the time interval is editable
    DONE = auto()


_BUTTON_LABEL = {
    _State.READY: "Start",
    _State.RUNNING: "Pause",
    _State.PAUSED: "Resume",
    _State.DONE: "Reset",
}


class _App:
    """State, widgets and drawing for one ``mlcv gd`` window."""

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
        self.x, self.y, self.true_beta = x, y, true_beta
        self.fonts = Fonts.default()

        def cell(row: str) -> tuple[int, int, int, int]:
            return (_COLS["init"], _ROWS[row], _CELL_W, _CELL_H)

        def field(top: int) -> tuple[int, int, int, int]:
            return (_FIELD_X, top, _FIELD_W, _CELL_H)

        self.fields = {
            "beta0": NumberField(
                cell("beta0"), beta0_init, lo=-1e6, hi=1e6, name="init β0"
            ),
            "beta1": NumberField(
                cell("beta1"), beta1_init, lo=-1e6, hi=1e6, name="init β1"
            ),
            "steps": NumberField(
                field(180), n_steps, integer=True, lo=1, hi=10_000,
                name="number of steps",
            ),
            "lr": NumberField(
                field(216), lr, lo=1e-12, hi=1e6, name="learning rate"
            ),
            "interval": NumberField(
                field(258), interval, lo=0.01, hi=10.0, name="time interval"
            ),
        }
        self.button = Button((_LEFT, 306, _RIGHT - _LEFT, 40), "Start")
        self.error: str | None = None
        self._enter(_State.READY)
        self._rebuild()

    # -- state -------------------------------------------------------------

    def _enter(self, state: _State) -> None:
        self.state, self.error = state, None
        self.button.label = _BUTTON_LABEL[state]
        editable = {
            _State.READY: set(self.fields),
            _State.PAUSED: {"interval"},
        }.get(state, set())
        for name, f in self.fields.items():
            f.enabled = name in editable
            if not f.enabled:
                f.cancel()
        if state is _State.READY:
            self.step = 0
        self.carry = 0.0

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

    def _commit_focused(self) -> None:
        for name, f in self.fields.items():
            if f.focused:
                self.error = f.commit()
                if self.error is None and name != "interval":
                    self._rebuild()

    def _on_button(self) -> None:
        if self.state is _State.RUNNING:
            self._enter(_State.PAUSED)
        elif self.state is _State.DONE:
            self._enter(_State.READY)
        else:
            self._enter(_State.RUNNING)

    # -- events --------------------------------------------------------------

    def handle(self, event: pygame.event.Event) -> bool:
        """Process one event; return False when the window should close."""
        import pygame

        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._commit_focused()
            if self.button.contains(event.pos):
                self._on_button()
            for f in self.fields.values():
                if f.enabled and f.contains(event.pos):
                    f.focus()
            return True
        if event.type != pygame.KEYDOWN:
            return True

        focused = next((f for f in self.fields.values() if f.focused), None)
        if focused is not None:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                self._commit_focused()
                return True
            if event.key == pygame.K_ESCAPE:
                focused.cancel()
                return True
            if focused.edit(event):
                return True
            self._commit_focused()  # any other key: commit, then act on it

        n = self.history.n_steps
        if event.key in (pygame.K_q, pygame.K_ESCAPE):
            return False
        if event.key == pygame.K_p:
            if self.state is _State.RUNNING:
                self._enter(_State.PAUSED)
            elif self.state is _State.PAUSED:
                self._enter(_State.RUNNING)
        elif event.key == pygame.K_r:
            self._enter(_State.READY)
        elif event.key == pygame.K_RIGHT and self.state is _State.PAUSED:
            self.step = min(self.step + 1, n)
            if self.step == n:
                self._enter(_State.DONE)
        elif event.key == pygame.K_LEFT and self.state in (
            _State.PAUSED,
            _State.DONE,
        ):
            self.step = max(self.step - 1, 0)
            if self.state is _State.DONE:
                self._enter(_State.PAUSED)
        return True

    def update(self, dt: float) -> None:
        """Advance the run by the time ``dt`` (seconds) since last frame."""
        if self.state is not _State.RUNNING:
            return
        interval = self.fields["interval"].value
        self.carry += dt
        while self.carry >= interval and self.step < self.history.n_steps:
            self.carry -= interval
            self.step += 1
        if self.step >= self.history.n_steps:
            self._enter(_State.DONE)

    # -- drawing -------------------------------------------------------------

    def _message(self) -> tuple[str, tuple[int, int, int]]:
        if self.error:
            return self.error, ERROR
        h = self.history
        messages = {
            _State.READY: "Set the initial β0 and β1, the number of steps "
            "and the learning rate, then click Start.",
            _State.RUNNING: "Running. Press p to pause.",
            _State.PAUSED: "Paused. You can change the time interval; it "
            "applies when you resume (p or Resume).",
        }
        if self.state is not _State.DONE:
            return messages[self.state], TEXT
        if h.diverged:
            text = (
                f"Diverged at step {h.n_steps}: the learning rate is too "
                "large. Press r and lower it."
            )
            return text, ERROR
        text = (
            f"Finished {h.n_steps} steps. The estimate converges to the "
            "least-squares fit, which sits off the true line because the "
            "data are noisy."
        )
        return text, TEXT

    def _draw_settings(self, surface: pygame.Surface) -> None:
        import pygame

        fonts, h, step = self.fonts, self.history, self.step
        draw_text(surface, "Parameters", (_LEFT, 38), fonts.title)
        for name, left in _COLS.items():
            draw_text(
                surface, name, (left + _CELL_W // 2, 72), fonts.small, MUTED,
                "midbottom",
            )
        current = {"beta0": h.beta0[step], "beta1": h.beta1[step]}
        for i, row in enumerate(("beta0", "beta1")):
            top = _ROWS[row]
            mid = top + _CELL_H // 2
            draw_text(
                surface, f"β{i}", (_LEFT, mid), fonts.body, TEXT, "midleft"
            )
            for col, value in (
                ("true", self.true_beta[i]),
                ("current", current[row]),
            ):
                rect = pygame.Rect(_COLS[col], top, _CELL_W, _CELL_H)
                draw_text(
                    surface, f"{value:.4g}", (rect.right - 8, mid), fonts.small,
                    TEXT, "midright",
                )

        labels = (
            ("number of steps", 180),
            ("learning rate", 216),
            ("time interval", 252),
            ("between steps (s)", 270),
        )
        for text, top in labels:
            draw_text(surface, text, (_LEFT, top + 6), fonts.small, MUTED)
        for f in self.fields.values():
            f.draw(surface, fonts.small)

        hovered = self.button.contains(pygame.mouse.get_pos())
        self.button.draw(surface, fonts.body, hovered)

        grad = float(np.hypot(h.grad_beta0[step], h.grad_beta1[step]))
        stats = (
            f"step {step} / {h.n_steps}",
            f"RSS {h.loss[step]:.6g}",
            f"|grad| {grad:.4g}",
        )
        for i, text in enumerate(stats):
            draw_text(surface, text, (_LEFT, 362 + 24 * i), fonts.body)

        message, color = self._message()
        for i, line in enumerate(
            wrap_text(message, fonts.small, _RIGHT - _LEFT)
        ):
            draw_text(surface, line, (_LEFT, 444 + 18 * i), fonts.small, color)

        legend = (
            (ESTIMATE, "estimate (line, path, RSS)"),
            (TRUE, "true line / true β"),
            (MINIMUM, "x: RSS minimum (least squares)"),
            (TEXT, "arrow: next step, -lr * grad"),
        )
        for i, (color, text) in enumerate(legend):
            top = 566 + 18 * i
            pygame.draw.rect(surface, color, (_LEFT, top + 4, 10, 10))
            draw_text(surface, text, (_LEFT + 16, top), fonts.small, MUTED)
        keys = ("p pause / resume   r reset   q quit",
                "left / right: step while paused")
        for i, text in enumerate(keys):
            draw_text(surface, text, (_LEFT, 656 + 18 * i), fonts.small, MUTED)

    def draw(self, surface: pygame.Surface) -> None:
        """Render the whole window."""
        surface.fill(BG)
        self.scene.draw(surface, self.step)
        self._draw_settings(surface)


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
        Data of shape ``(n,)``.
    true_beta : tuple of float
        ``(beta0, beta1)`` of the line the data was drawn from.
    beta0_init, beta1_init : float
        Starting intercept and slope; editable in the window before Start.
    n_steps : int
        Number of gradient-descent updates.
    lr : float
        Learning rate.
    interval : float
        Seconds between drawn steps.
    """
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    try:
        screen = pygame.display.set_mode(WINDOW)
        pygame.display.set_caption("mlcv gd: gradient descent")
        app = _App(
            x, y, true_beta, beta0_init, beta1_init, n_steps, lr, interval
        )
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = clock.tick(60) / 1000.0
            for event in pygame.event.get():
                running = app.handle(event) and running
            app.update(dt)
            app.draw(screen)
            pygame.display.flip()
    finally:
        pygame.quit()
