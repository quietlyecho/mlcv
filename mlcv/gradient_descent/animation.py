"""The ``mlcv gd`` window: plot panels, settings column and event loop.

The layout follows the "Interfaces" slides. Left: the three plot panels.
Right, top to bottom: a row of buttons, then boxes for the parameters, the
hyperparameters, the visualization settings and the cost function value,
and an information box.

The window opens in a *ready* state, where the initial β0/β1, the number of
steps, the learning rate and the time between steps can be edited. ``p``
(or its button) starts the run, then pauses and resumes it. While paused
mid-run only the time between steps can change, and it applies on resume.
While paused, ``←``/``→`` (or their buttons) step backward/forward,
repeating while held. Hovering over a term such as RSS explains it in the
information box, which scrolls with the mouse wheel.
"""

from __future__ import annotations

import os
import re
from enum import Enum, auto
from typing import TYPE_CHECKING

from mlcv.gradient_descent._pygame_draw import (
    BG,
    ERROR,
    GRID,
    MUTED,
    PANEL,
    TEXT,
    WINDOW,
    Color,
    Fonts,
    draw_text,
    wrap_text,
)
from mlcv.gradient_descent._pygame_widgets import Button, NumberField
from mlcv.gradient_descent.core import FloatArray, run_gradient_descent
from mlcv.gradient_descent.scene import Scene

if TYPE_CHECKING:
    import pygame

# Settings column geometry (pixels), top to bottom.
_LEFT, _RIGHT = 933, 1254  # column edges
_TEXT_X = _LEFT + 14  # left edge of labels inside the boxes
_BUTTONS_TOP, _BUTTON_W, _BUTTON_H, _BUTTON_GAP = 64, 60, 41, 5
_COLS = {"true": 1033, "init": 1105, "current": 1177}  # cell left edges
_CELL_W, _CELL_H = 64, 28
_BOXES = {  # (top, height) of each outlined group
    "parameters": (114, 116),
    "hyperparameters": (238, 108),
    "visualization": (354, 76),
    "cost": (438, 70),
}
_ROWS = {  # cell top edges
    "beta0": 150, "beta1": 188,
    "steps": 272, "lr": 308,
    "interval": 378,
    "cost": 459,
}
_INFO_RECT = (_LEFT, 516, _RIGHT - _LEFT, 142)  # information box
_SCROLL_STEP = 18  # pixels per mouse-wheel notch

# Holding an arrow key or step button: first repeat after the delay, then
# one step per interval (seconds), like a keyboard's own auto-repeat.
_REPEAT_DELAY = 0.35
_REPEAT_EVERY = 0.05

# Terms explained when the mouse is over a label that contains them.
_GLOSSARY = {
    "RSS": "RSS stands for Residual Sum of Squares. It's a common "
    "statistic to be used as the cost function in a linear regression "
    "problem.",
}
_HINT = "Hover over RSS to see what it means."


class _State(Enum):
    READY = auto()  # before the run starts: everything editable
    RUNNING = auto()
    PAUSED = auto()  # mid-run: only the time interval is editable
    DONE = auto()


_PLAY_LABEL = {
    _State.READY: "Start\n(p)",
    _State.RUNNING: "Pause\n(p)",
    _State.PAUSED: "Resume\n(p)",
    _State.DONE: "Resume\n(p)",
}


def _button_rect(i: int) -> tuple[int, int, int, int]:
    left = _LEFT + i * (_BUTTON_W + _BUTTON_GAP)
    return (left, _BUTTONS_TOP, _BUTTON_W, _BUTTON_H)


def _box_rect(name: str) -> tuple[int, int, int, int]:
    top, height = _BOXES[name]
    return (_LEFT, top, _RIGHT - _LEFT, height)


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

        # Every editable field sits in the "Init" (also "Total") column.
        def cell(row: str, width: int = _CELL_W) -> tuple[int, int, int, int]:
            return (_COLS["init"], _ROWS[row], width, _CELL_H)

        lr_width = _COLS["current"] + _CELL_W - _COLS["init"]
        self.fields = {
            "beta0": NumberField(
                cell("beta0"), beta0_init, lo=-1e6, hi=1e6, name="Init β0"
            ),
            "beta1": NumberField(
                cell("beta1"), beta1_init, lo=-1e6, hi=1e6, name="Init β1"
            ),
            "steps": NumberField(
                cell("steps"), n_steps, integer=True, lo=1, hi=10_000,
                name="Number of steps",
            ),
            # No "current" cell on this row, so the field may use its space.
            "lr": NumberField(
                cell("lr", lr_width), lr, lo=1e-12, hi=1e6,
                name="Learning rate",
            ),
            "interval": NumberField(
                cell("interval"), interval, lo=0.01, hi=10.0,
                name="Time interval",
            ),
        }
        # One row, in the order of the "Interfaces" slide.
        self.buttons = {
            "reset": Button(_button_rect(0), "Reset\n(r)"),
            "play": Button(_button_rect(1), "", primary=True),
            "prev": Button(_button_rect(2), "Prev step\n(←)"),
            "next": Button(_button_rect(3), "Next step\n(→)"),
            "quit": Button(_button_rect(4), "Quit\n(q)"),
        }
        self.error: str | None = None
        self.held: str | None = None  # "prev" or "next" while held down
        self.repeat_in = 0.0  # seconds until its next repeat
        # The information box keeps the last hovered term until something
        # else needs the space, so the mouse can move in and scroll it.
        self.sticky_term: str | None = None
        self.scroll = 0
        self.max_scroll = 0
        self.info_key: tuple[str | None, str] | None = None
        self._enter(_State.READY)
        self._rebuild()

    # -- state -------------------------------------------------------------

    def _enter(self, state: _State) -> None:
        self.state, self.error, self.sticky_term = state, None, None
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
                if self.error is not None:
                    self.sticky_term = None
                elif name != "interval":
                    self._rebuild()

    def _sync_buttons(self) -> None:
        """Label the play button and enable only the actions possible now."""
        b, state = self.buttons, self.state
        b["play"].label = _PLAY_LABEL[state]
        b["play"].enabled = state is not _State.DONE
        b["prev"].enabled = (
            state in (_State.PAUSED, _State.DONE) and self.step > 0
        )
        b["next"].enabled = state is _State.PAUSED
        b["reset"].enabled = state is not _State.READY

    def _act(self, action: str) -> bool:
        """Do a button's action; return False when the window should close.

        ``prev`` and ``next`` start repeating, as if held, when they step.
        """
        if action == "quit":
            return False
        if action == "play":
            if self.state is _State.RUNNING:
                self._enter(_State.PAUSED)
            elif self.state in (_State.READY, _State.PAUSED):
                self._enter(_State.RUNNING)
        elif action == "reset":
            self._enter(_State.READY)
        elif action in ("prev", "next") and self._nudge(action):
            self.held, self.repeat_in = action, _REPEAT_DELAY
        return True

    def _nudge(self, action: str) -> bool:
        """Step once for ``prev``/``next``; return False if it can't now."""
        n = self.history.n_steps
        if action == "next" and self.state is _State.PAUSED:
            self.step = min(self.step + 1, n)
            if self.step == n:
                self._enter(_State.DONE)
            return True
        if action == "prev" and self.state in (_State.PAUSED, _State.DONE):
            if self.step == 0:
                return False
            self.step -= 1
            if self.state is _State.DONE:
                self._enter(_State.PAUSED)
            return True
        return False

    # -- events --------------------------------------------------------------

    def handle(self, event: pygame.event.Event) -> bool:
        """Process one event; return False when the window should close."""
        import pygame

        keys = {
            pygame.K_p: "play",
            pygame.K_r: "reset",
            pygame.K_q: "quit",
            pygame.K_ESCAPE: "quit",
            pygame.K_LEFT: "prev",
            pygame.K_RIGHT: "next",
        }
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not pygame.Rect(_INFO_RECT).collidepoint(event.pos):
                self.sticky_term = None
            self._commit_focused()
            self._sync_buttons()
            for action, button in self.buttons.items():
                if button.contains(event.pos):
                    return self._act(action)
            for f in self.fields.values():
                if f.enabled and f.contains(event.pos):
                    f.focus()
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.held = None
            return True
        if event.type == pygame.MOUSEWHEEL:
            if pygame.Rect(_INFO_RECT).collidepoint(pygame.mouse.get_pos()):
                self.scroll -= event.y * _SCROLL_STEP  # wheel up: y > 0
                self.scroll = max(0, min(self.scroll, self.max_scroll))
            return True
        if event.type == pygame.KEYUP and keys.get(event.key) == self.held:
            self.held = None
            return True
        if event.type == pygame.WINDOWFOCUSLOST:
            self.held = None  # its key-up would go to another window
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

        action = keys.get(event.key)
        return True if action is None else self._act(action)

    def update(self, dt: float) -> None:
        """Advance the run by the time ``dt`` (seconds) since last frame."""
        if self.held is not None:
            self.repeat_in -= dt
            while self.held is not None and self.repeat_in <= 0.0:
                if self._nudge(self.held):
                    self.repeat_in += _REPEAT_EVERY
                else:
                    self.held = None  # reached either end of the run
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

    def _message(self) -> tuple[str, Color]:
        if self.error:
            return self.error, ERROR
        h = self.history
        messages = {
            _State.READY: "Set the initial β0 and β1, the number of steps "
            "and the learning rate, then press Start (p).",
            _State.RUNNING: "Running. Press Pause (p) to stop and step "
            "through the run.",
            _State.PAUSED: "Paused. Step with ← and →; hold to keep going. "
            "You can change the time interval; it applies when you resume.",
        }
        if self.state is not _State.DONE:
            return messages[self.state], TEXT
        if h.diverged:
            text = (
                f"Diverged at step {h.n_steps}: the learning rate is too "
                "large. Press Reset (r) and lower it."
            )
            return text, ERROR
        text = (
            f"Finished {h.n_steps} steps. The estimate converges to the "
            "least-squares fit, which sits off the true line because the "
            "data are noisy."
        )
        return text, TEXT

    def _value_cell(
        self, surface: pygame.Surface, row: str, text: str
    ) -> None:
        """A read-only value, boxed, right-aligned to the Current column;
        it grows leftward if the text is wide."""
        import pygame

        right = _COLS["current"] + _CELL_W
        width = max(_CELL_W, self.fonts.small.size(text)[0] + 16)
        rect = pygame.Rect(right - width, _ROWS[row], width, _CELL_H)
        pygame.draw.rect(surface, GRID, rect, width=1, border_radius=4)
        draw_text(
            surface, text, (rect.right - 8, rect.centery), self.fonts.small,
            TEXT, "midright",
        )

    def _draw_settings(self, surface: pygame.Surface) -> None:
        import pygame

        fonts, h, step = self.fonts, self.history, self.step
        for name in _BOXES:
            pygame.draw.rect(
                surface, GRID, _box_rect(name), width=1, border_radius=4
            )

        def header(text: str, col: str, row: str) -> None:
            draw_text(
                surface, text, (_COLS[col] + _CELL_W // 2, _ROWS[row] - 6),
                fonts.small, MUTED, "midbottom",
            )

        def label(text: str, row: str, dy: int = 0) -> None:
            mid = _ROWS[row] + _CELL_H // 2 + dy
            draw_text(surface, text, (_TEXT_X, mid), fonts.small, MUTED,
                      "midleft")

        # Parameters: true / init / current β.
        for text, col in (("True", "true"), ("Init", "init"),
                          ("Current", "current")):
            header(text, col, "beta0")
        for i, row in enumerate(("beta0", "beta1")):
            mid = _ROWS[row] + _CELL_H // 2
            draw_text(
                surface, f"β{i}", (_TEXT_X, mid), fonts.body, TEXT, "midleft"
            )
            for col, value in (
                ("true", self.true_beta[i]),
                ("current", h.beta[i, step]),
            ):
                rect = pygame.Rect(_COLS[col], _ROWS[row], _CELL_W, _CELL_H)
                pygame.draw.rect(surface, GRID, rect, width=1, border_radius=4)
                draw_text(
                    surface, f"{value:.4g}", (rect.right - 8, rect.centery),
                    fonts.small, TEXT, "midright",
                )

        # Hyperparameters, visualization settings and cost function value.
        header("Total", "init", "steps")
        header("Current", "current", "steps")
        label("Number of steps", "steps")
        self._value_cell(surface, "steps", str(step))
        label("Learning rate", "lr")
        label("Time interval", "interval", -9)
        label("between steps (s)", "interval", 9)
        label("Cost function value", "cost")
        self._value_cell(surface, "cost", f"{h.loss[0, step]:.6g}")
        for f in self.fields.values():
            f.draw(surface, fonts.small)

        self._sync_buttons()
        mouse = pygame.mouse.get_pos()
        for button in self.buttons.values():
            button.draw(surface, fonts.tiny, button.contains(mouse))

    def _draw_info(self, surface: pygame.Surface) -> None:
        """The information box: the sticky term's explanation, else the
        status message, clipped and scrolled."""
        import pygame

        fonts = self.fonts
        rect = pygame.Rect(_INFO_RECT)
        pad = 14
        inner = rect.inflate(-2 * pad, -2 * pad)
        term = None if self.error else self.sticky_term
        if term is not None:
            body, color = _GLOSSARY[term], TEXT
        else:
            body, color = self._message()
        key = (term, body)
        if key != self.info_key:
            self.info_key, self.scroll = key, 0

        # (text, font, colour, line height) top to bottom.
        lines: list[tuple[str, pygame.font.Font, Color, int]] = []
        if term is not None:
            lines.append((term, fonts.title, TEXT, 28))
        lines += [
            (line, fonts.small, color, 18)
            for line in wrap_text(body, fonts.small, inner.w - 8)
        ]
        if term is None:
            lines.append(("", fonts.small, MUTED, 10))
            lines += [
                (line, fonts.small, MUTED, 18)
                for line in wrap_text(_HINT, fonts.small, inner.w - 8)
            ]
        height = sum(step for *_, step in lines)
        self.max_scroll = max(0, height - inner.h)
        self.scroll = max(0, min(self.scroll, self.max_scroll))

        pygame.draw.rect(surface, PANEL, rect, border_radius=4)
        pygame.draw.rect(surface, GRID, rect, width=1, border_radius=4)
        surface.set_clip(inner)
        top = inner.top - self.scroll
        for text, font, line_color, step in lines:
            draw_text(surface, text, (inner.left, top), font, line_color)
            top += step
        surface.set_clip(None)
        if self.max_scroll:  # thin bar: visible share and position
            track = pygame.Rect(rect.right - 6, inner.top, 2, inner.h)
            bar_h = max(12, inner.h * inner.h // height)
            bar_top = track.top + (inner.h - bar_h) * self.scroll // max(
                self.max_scroll, 1
            )
            pygame.draw.rect(surface, GRID, track)
            pygame.draw.rect(surface, MUTED, (track.left, bar_top, 2, bar_h))

    def draw(self, surface: pygame.Surface) -> None:
        """Render the whole window."""
        import pygame

        surface.fill(BG)
        labels = self.scene.draw(surface, self.step)
        term = _hovered_term(labels, pygame.mouse.get_pos())
        if term is not None:
            self.sticky_term = term
        self._draw_settings(surface)
        self._draw_info(surface)


def _hovered_term(
    labels: list[tuple[str, pygame.Rect]], pos: tuple[int, int]
) -> str | None:
    """The glossary term in the label under ``pos``, if there is one."""
    for text, rect in labels:
        if rect.collidepoint(pos):
            for term in _GLOSSARY:
                if re.search(rf"\b{re.escape(term)}\b", text):
                    return term
    return None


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
