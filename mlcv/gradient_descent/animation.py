"""The ``mlcv gd`` window: plot panels, settings column and event loop.

The layout follows the "Interfaces" slides. A heading across the top;
left, the three plot panels; right, top to bottom: a row of buttons, then
boxes for the parameters (p2.a), the hyperparameters (p2.b), the
visualization settings (p2.c) and the status (p2.d: iterating step and
cost function value).

The window opens in a *ready* state, where the initial β0/β1, the number of
steps, the learning rate and the time between steps can be edited. ``p``
(or its button) starts the run, then pauses and resumes it. While paused
mid-run only the time between steps can change, and it applies on resume.
While paused, ``←``/``→`` (or their buttons) step backward/forward,
repeating while held. An invalid entry stays in its field, in red, until
it is fixed or cancelled with Esc.
"""

from __future__ import annotations

import os
from enum import Enum, auto
from typing import TYPE_CHECKING

from mlcv.gradient_descent._pygame_draw import (
    BG,
    ERROR,
    GRID,
    MUTED,
    TEXT,
    WINDOW,
    Color,
    Fonts,
    draw_text,
)
from mlcv.gradient_descent._pygame_widgets import Button, NumberField
from mlcv.gradient_descent.core import FloatArray, run_gradient_descent
from mlcv.gradient_descent.scene import Scene

if TYPE_CHECKING:
    import pygame

_HEADING = "Gradient Descent with Linear Regression"

# Values that change during a run (current β, step, cost), once it starts:
# a darker shade of the estimate's orange, dark enough for small text
# (4.8:1 against the background).
_LIVE: Color = (168, 74, 14)

# Settings column geometry (pixels), as on the "Interfaces" slide. Its
# right margin equals p1's left margin (15 px).
_LEFT, _RIGHT = 944, 1265  # column edges
_TEXT_X = _LEFT + 15  # left edge of labels inside the boxes
# Five equal buttons, equal gaps, spanning the column exactly.
_BUTTONS_TOP, _BUTTON_W, _BUTTON_H, _BUTTON_GAP = 95, 61, 38, 4
_COLS = {"true": 1045, "init": 1116, "current": 1187}  # cell left edges
_CELL_W, _CELL_H = 60, 20
_BOXES = {  # (top, height) of each outlined group
    "parameters": (148, 108),  # p2.a
    "hyperparameters": (269, 100),  # p2.b
    "visualization": (383, 70),  # p2.c
    "status": (466, 80),  # p2.d (taller than the slide, for its header)
}
_TITLES = {  # section titles: (text, top)
    "parameters": ("Parameters", 156),
    "hyperparameters": ("Hyper-parameters", 277),
}
_ROWS = {  # cell top edges
    "beta0": 200, "beta1": 224,
    "steps": 308, "lr": 336,
    "interval": 408,
    "step_now": 492, "cost": 518,
}

# Holding an arrow key or step button: first repeat after the delay, then
# one step per interval (seconds), like a keyboard's own auto-repeat.
_REPEAT_DELAY = 0.35
_REPEAT_EVERY = 0.05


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


def _fit_number(value: float, font: pygame.font.Font, width: int) -> str:
    """``value`` with as many significant digits (4 down to 1) as fit in
    ``width`` pixels, e.g. ``-1.376e+05`` becomes ``-1e+05``."""
    for digits in (4, 3, 2, 1):
        text = f"{value:.{digits}g}"
        if font.size(text)[0] <= width:
            break
    return text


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

        # Every editable field sits in the "Init" column.
        def cell(row: str) -> tuple[int, int, int, int]:
            return (_COLS["init"], _ROWS[row], _CELL_W, _CELL_H)

        self.fields = {
            "beta0": NumberField(
                cell("beta0"), beta0_init, lo=-1e6, hi=1e6, name="Init β0"
            ),
            "beta1": NumberField(
                cell("beta1"), beta1_init, lo=-1e6, hi=1e6, name="Init β1"
            ),
            "steps": NumberField(
                cell("steps"), n_steps, integer=True, lo=1, hi=10_000,
                name="Total iterating steps",
            ),
            "lr": NumberField(
                cell("lr"), lr, lo=1e-12, hi=1e6, name="Learning rate"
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
        # The last rejected entry's reason; the field itself shows it in red.
        self.error: str | None = None
        self.held: str | None = None  # "prev" or "next" while held down
        self.hold_by: set[str] = set()  # "key" and/or "mouse" holding it
        self.repeat_in = 0.0  # seconds until its next repeat
        self._enter(_State.READY)
        self._rebuild()

    # -- state -------------------------------------------------------------

    def _enter(self, state: _State) -> None:
        self.state, self.error = state, None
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

    def _commit_focused(self) -> bool:
        """Commit the field being edited; return True if it was rejected."""
        for name, f in self.fields.items():
            if f.focused:
                self.error = f.commit()
                if self.error is not None:
                    return True
                if name != "interval":
                    self._rebuild()
        return False

    def _sync_buttons(self) -> None:
        """Label the play button and enable only the actions possible now."""
        b, state = self.buttons, self.state
        b["play"].label = _PLAY_LABEL[state]
        invalid = any(f.invalid for f in self.fields.values())
        b["play"].enabled = state is not _State.DONE and not invalid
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
            if self.held != action:
                self.hold_by = set()
            self.held, self.repeat_in = action, _REPEAT_DELAY
        return True

    def _release(self, source: str) -> None:
        """Stop holding by ``source``; the repeat ends when nothing holds."""
        self.hold_by.discard(source)
        if not self.hold_by:
            self.held = None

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
            if self.buttons["quit"].contains(event.pos):
                return False  # quitting needs no valid entry
            if self._commit_focused():
                return True  # keep the rejected entry in view; don't act
            self._sync_buttons()
            for action, button in self.buttons.items():
                if button.contains(event.pos):
                    keep_open = self._act(action)
                    if self.held == action:
                        self.hold_by.add("mouse")
                    return keep_open
            for f in self.fields.values():
                if f.enabled and f.contains(event.pos):
                    f.focus()
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._release("mouse")
            return True
        if event.type == pygame.KEYUP and keys.get(event.key) == self.held:
            self._release("key")
            return True
        if event.type == pygame.WINDOWFOCUSLOST:
            # Key-ups and mouse-ups now go to another window.
            self.held, self.hold_by = None, set()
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
                self.error = None
                return True
            if focused.edit(event):
                return True
            if event.key == pygame.K_q:
                return False  # quitting needs no valid entry
            # Any other key: commit, then act on it unless it was rejected.
            if self._commit_focused():
                return True

        action = keys.get(event.key)
        if action is None:
            return True
        keep_open = self._act(action)
        if self.held == action:
            self.hold_by.add("key")
        return keep_open

    def update(self, dt: float) -> None:
        """Advance the run by the time ``dt`` (seconds) since last frame."""
        import pygame

        if (
            self.held is not None
            and "mouse" in self.hold_by
            and not self.buttons[self.held].contains(pygame.mouse.get_pos())
        ):
            self._release("mouse")  # the cursor slid off the button
        if self.held is not None:
            self.repeat_in -= dt
            while self.held is not None and self.repeat_in <= 0.0:
                if self._nudge(self.held):
                    self.repeat_in += _REPEAT_EVERY
                else:  # reached either end of the run
                    self.held, self.hold_by = None, set()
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

    def _value_cell(
        self,
        surface: pygame.Surface,
        row: str,
        text: str,
        color: Color = TEXT,
    ) -> None:
        """A read-only value, boxed, right-aligned to the Current column;
        it grows leftward if the text is wide."""
        import pygame

        right = _COLS["current"] + _CELL_W
        width = max(_CELL_W, self.fonts.small.size(text)[0] + 12)
        rect = pygame.Rect(right - width, _ROWS[row], width, _CELL_H)
        border = ERROR if color == ERROR else GRID
        pygame.draw.rect(surface, border, rect, width=1, border_radius=4)
        draw_text(
            surface, text, (rect.right - 6, rect.centery), self.fonts.small,
            color, "midright",
        )

    def _draw_settings(self, surface: pygame.Surface) -> None:
        import pygame

        fonts, h, step = self.fonts, self.history, self.step
        # Changing values: dark grey before Start, then orange (red if the
        # run diverged).
        if self.state is _State.READY:
            live = TEXT
        else:
            live = ERROR if h.diverged else _LIVE
        for name in _BOXES:
            pygame.draw.rect(
                surface, GRID, _box_rect(name), width=1, border_radius=4
            )
        for text, top in _TITLES.values():
            draw_text(surface, text, (_COLS["true"], top), fonts.small, TEXT)

        def label(text: str, row: str, dy: int = 0) -> None:
            mid = _ROWS[row] + _CELL_H // 2 + dy
            draw_text(surface, text, (_TEXT_X, mid), fonts.small, MUTED,
                      "midleft")

        # Parameters (p2.a): true / init / current β.
        for text, col in (("True", "true"), ("Init", "init"),
                          ("Current", "current")):
            draw_text(
                surface, text,
                (_COLS[col] + _CELL_W // 2, _ROWS["beta0"] - 4),
                fonts.small, MUTED, "midbottom",
            )
        for i, row in enumerate(("beta0", "beta1")):
            mid = _ROWS[row] + _CELL_H // 2
            draw_text(
                surface, f"β{i}", (_TEXT_X, mid), fonts.small, TEXT, "midleft"
            )
            for col, value, color in (
                ("true", self.true_beta[i], TEXT),
                ("current", h.beta[i, step], live),
            ):
                rect = pygame.Rect(_COLS[col], _ROWS[row], _CELL_W, _CELL_H)
                pygame.draw.rect(surface, GRID, rect, width=1, border_radius=4)
                text = _fit_number(value, fonts.small, _CELL_W - 12)
                draw_text(
                    surface, text, (rect.right - 6, rect.centery),
                    fonts.small, color, "midright",
                )

        # Hyperparameters (p2.b) and visualization settings (p2.c).
        label("Total iterating steps", "steps")
        label("Learning rate", "lr")
        label("Time interval", "interval", -8)
        label("between steps (s)", "interval", 8)
        for f in self.fields.values():
            f.draw(surface, fonts.small)

        # Status (p2.d): where the run is, and its cost. A diverged run
        # stops early, so it shows in red against the steps requested.
        total = int(self.fields["steps"].value)
        draw_text(
            surface, "Current",
            (_COLS["current"] + _CELL_W // 2, _ROWS["step_now"] - 4),
            fonts.small, MUTED, "midbottom",
        )
        label("Iterating step", "step_now")
        self._value_cell(surface, "step_now", f"{step}/{total}", live)
        label("Cost function value", "cost")
        self._value_cell(surface, "cost", f"{h.loss[0, step]:.6g}", live)

        self._sync_buttons()
        mouse = pygame.mouse.get_pos()
        for button in self.buttons.values():
            button.draw(surface, fonts.tiny, button.contains(mouse))

    def draw(self, surface: pygame.Surface) -> None:
        """Render the whole window."""
        surface.fill(BG)
        draw_text(
            surface, _HEADING, (WINDOW[0] // 2, 30), self.fonts.heading,
            TEXT, "midtop",
        )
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
