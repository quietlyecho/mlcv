"""The window shared by concepts that play a run step by step.

:class:`StepApp` holds everything ``mlcv gd`` and ``mlcv logreg`` have in
common: states, keys, buttons, the settings column and the event loop. A
concept subclasses it to supply its run, its plots and its texts.

The layout follows the "Interfaces" slides. A heading across the top;
left, the plot panels; right, top to bottom: a row of buttons, then boxes
for the parameters (p2.a), the hyperparameters (p2.b), the visualization
settings (p2.c) and the status (p2.d: iterating step and cost function
value).

The window opens in a *ready* state, where the initial β values, the number
of steps, the learning rate and the time between steps can be edited. ``p``
(or its button) starts the run, then pauses and resumes it. While paused
mid-run only the time between steps can change, and it applies on resume.
While paused, ``←``/``→`` (or their buttons) step backward/forward,
repeating while held. An invalid entry stays in its field, in red, until
it is fixed or cancelled with Esc.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from mlcv._pygame_draw import (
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
)
from mlcv._pygame_widgets import Button, NumberField

if TYPE_CHECKING:
    import pygame

# Values that change during a run (current β, step, cost), once it starts:
# a darker shade of the estimate's orange, dark enough for small text
# (4.8:1 against the background).
_LIVE: Color = (168, 74, 14)

# Settings column geometry (pixels), as on the "Interfaces" slides. Its
# right margin equals p1's left margin (15 px).
LEFT, RIGHT = 944, 1265  # column edges
TEXT_X = LEFT + 15  # left edge of labels inside the boxes
# Five equal buttons, equal gaps, spanning the column exactly.
_BUTTONS_TOP, _BUTTON_W, _BUTTON_H, _BUTTON_GAP = 95, 61, 38, 4
COLS = {"true": 1045, "init": 1116, "current": 1187}  # cell left edges
CELL_W, CELL_H = 60, 20
_BOXES = {  # (top, height) of each outlined group
    "parameters": (148, 108),  # p2.a
    "hyperparameters": (269, 100),  # p2.b
    "visualization": (383, 70),  # p2.c
    "status": (466, 98),  # p2.d
}
_STEPS_TOP, _LR_TOP, _INTERVAL_TOP = 308, 336, 418  # cell top edges

# Holding an arrow key or step button: first repeat after the delay, then
# one step per interval (seconds), like a keyboard's own auto-repeat.
_REPEAT_DELAY = 0.35
_REPEAT_EVERY = 0.05


class State(Enum):
    """What the window is doing, which decides what can be edited."""

    READY = auto()  # before the run starts: everything editable
    RUNNING = auto()
    PAUSED = auto()  # mid-run: only the time interval is editable
    DONE = auto()


_PLAY_LABEL = {
    State.READY: "Start\n(p)",
    State.RUNNING: "Pause\n(p)",
    State.PAUSED: "Resume\n(p)",
    State.DONE: "Resume\n(p)",
}


class _History(Protocol):
    """What :class:`StepApp` reads from a run (any class with these fits)."""

    @property
    def beta(self) -> NDArray[np.float64]: ...  # (betas, n_steps + 1)

    @property
    def n_steps(self) -> int: ...


class _Scene(Protocol):
    """What :class:`StepApp` needs from a concept's plots."""

    def draw(self, surface: pygame.Surface, step: int) -> None: ...


def _button_rect(i: int) -> tuple[int, int, int, int]:
    left = LEFT + i * (_BUTTON_W + _BUTTON_GAP)
    return (left, _BUTTONS_TOP, _BUTTON_W, _BUTTON_H)


def _box_rect(name: str) -> tuple[int, int, int, int]:
    top, height = _BOXES[name]
    return (LEFT, top, RIGHT - LEFT, height)


def _fit_number(value: float, font: pygame.font.Font, width: int) -> str:
    """``value`` with as many significant digits (4 down to 1) as fit in
    ``width`` pixels, e.g. ``-1.376e+05`` becomes ``-1e+05``."""
    for digits in (4, 3, 2, 1):
        text = f"{value:.{digits}g}"
        if font.size(text)[0] <= width:
            break
    return text


class StepApp(ABC):
    """State, widgets and drawing for one concept's window.

    A subclass sets the class attributes below where the defaults don't
    fit, and implements ``_rebuild`` and ``_cost``. Its ``__init__`` must
    store what ``_rebuild`` needs before calling this one, which calls it.

    Parameters
    ----------
    true_beta : tuple of float
        The β values the data was drawn from: ``(beta0, beta1, ...)``.
    beta_init : tuple of float
        Starting values, in the same order; editable before the start.
    n_steps : int
        Number of updates.
    lr : float
        Learning rate.
    interval : float
        Seconds between drawn steps.

    Attributes
    ----------
    HEADING : str
        Text across the top of the window.
    PARAMETERS_TOP : int
        Top of the p2.a title, in pixels.
    BETA_TOPS : tuple of int
        Top of each β row's cells in p2.a, one per β.
    STEP_TOP, COST_TOP : int
        Top of the two rows' cells in p2.d.
    COST_LABEL : tuple of str
        Label of the cost in p2.d, one or two lines.
    history : _History
        The current run; set by ``_rebuild``.
    scene : _Scene
        The plots of that run; set by ``_rebuild``.
    """

    HEADING: str
    PARAMETERS_TOP = 156
    BETA_TOPS: tuple[int, ...] = (200, 224)
    STEP_TOP, COST_TOP = 512, 536
    COST_LABEL: tuple[str, ...] = ("Cost function value",)

    history: _History
    scene: _Scene

    def __init__(
        self,
        true_beta: tuple[float, ...],
        beta_init: tuple[float, ...],
        n_steps: int,
        lr: float,
        interval: float,
    ) -> None:
        self.true_beta = true_beta
        self.fonts = Fonts.default()

        # Every editable field sits in the "Init" column.
        def cell(top: int) -> tuple[int, int, int, int]:
            return (COLS["init"], top, CELL_W, CELL_H)

        self.fields = {
            f"beta{i}": NumberField(cell(top), value, lo=-1e6, hi=1e6)
            for i, (top, value) in enumerate(
                zip(self.BETA_TOPS, beta_init, strict=True)
            )
        }
        self.fields["steps"] = NumberField(
            cell(_STEPS_TOP), n_steps, integer=True, lo=1, hi=10_000
        )
        self.fields["lr"] = NumberField(cell(_LR_TOP), lr, lo=1e-12, hi=1e6)
        self.fields["interval"] = NumberField(
            cell(_INTERVAL_TOP), interval, lo=0.01, hi=10.0
        )
        # One row, in the order of the "Interfaces" slides.
        self.buttons = {
            "reset": Button(_button_rect(0), "Reset\n(r)"),
            "play": Button(_button_rect(1), "", primary=True),
            "prev": Button(_button_rect(2), "Prev step\n(←)"),
            "next": Button(_button_rect(3), "Next step\n(→)"),
            "quit": Button(_button_rect(4), "Quit\n(q)"),
        }
        self.held: str | None = None  # "prev" or "next" while held down
        self.hold_by: set[str] = set()  # "key" and/or "mouse" holding it
        self.repeat_in = 0.0  # seconds until its next repeat
        self._enter(State.READY)
        self._rebuild()

    # -- supplied by each concept --------------------------------------------

    @abstractmethod
    def _rebuild(self) -> None:
        """Redo the run with the fields' values: set ``history``, ``scene``."""

    @abstractmethod
    def _cost(self) -> float:
        """Cost function value at the current step."""

    def _alert(self) -> bool:
        """Whether the run failed, so its values show in red once started."""
        return False

    # -- state -------------------------------------------------------------

    def _enter(self, state: State) -> None:
        self.state = state
        editable = {
            State.READY: set(self.fields),
            State.PAUSED: {"interval"},
        }.get(state, set())
        for name, f in self.fields.items():
            f.enabled = name in editable
            if not f.enabled:
                f.cancel()
        if state is State.READY:
            self.step = 0
        self.carry = 0.0

    def _commit_focused(self) -> bool:
        """Commit the field being edited; return True if it was rejected."""
        for name, f in self.fields.items():
            if f.focused:
                if not f.commit():
                    return True
                if name != "interval":
                    self._rebuild()
        return False

    def _sync_buttons(self) -> None:
        """Label the play button and enable only the actions possible now."""
        b, state = self.buttons, self.state
        b["play"].label = _PLAY_LABEL[state]
        invalid = any(f.invalid for f in self.fields.values())
        b["play"].enabled = state is not State.DONE and not invalid
        b["prev"].enabled = (
            state in (State.PAUSED, State.DONE) and self.step > 0
        )
        b["next"].enabled = state is State.PAUSED
        b["reset"].enabled = state is not State.READY

    def _act(self, action: str) -> bool:
        """Do a button's action; return False when the window should close.

        ``prev`` and ``next`` start repeating, as if held, when they step.
        """
        if action == "quit":
            return False
        if action == "play":
            if self.state is State.RUNNING:
                self._enter(State.PAUSED)
            elif self.state in (State.READY, State.PAUSED):
                self._enter(State.RUNNING)
        elif action == "reset":
            self._enter(State.READY)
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
        if action == "next" and self.state is State.PAUSED:
            self.step = min(self.step + 1, n)
            if self.step == n:
                self._enter(State.DONE)
            return True
        if action == "prev" and self.state in (State.PAUSED, State.DONE):
            if self.step == 0:
                return False
            self.step -= 1
            if self.state is State.DONE:
                self._enter(State.PAUSED)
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
        if self.state is not State.RUNNING:
            return
        interval = self.fields["interval"].value
        self.carry += dt
        while self.carry >= interval and self.step < self.history.n_steps:
            self.carry -= interval
            self.step += 1
        if self.step >= self.history.n_steps:
            self._enter(State.DONE)

    # -- drawing -------------------------------------------------------------

    def _live_cell(
        self, surface: pygame.Surface, col: str, top: int, text: str
    ) -> None:
        """A cell for a value that changes during the run: dark grey before
        Start, then orange (red, with a red outline, if the run failed)."""
        if self.state is State.READY:
            self._cell(surface, col, top, text)
        elif self._alert():
            self._cell(surface, col, top, text, ERROR, border=ERROR)
        else:
            self._cell(surface, col, top, text, _LIVE)

    def _cell(
        self,
        surface: pygame.Surface,
        col: str,
        top: int,
        text: str,
        color: Color = TEXT,
        border: Color = GRID,
    ) -> None:
        """A read-only value, boxed in column ``col`` with its top at ``top``.

        The box keeps its left edge and grows rightward if the text is too
        wide.
        """
        import pygame

        width = max(CELL_W, self.fonts.small.size(text)[0] + 12)
        rect = pygame.Rect(COLS[col], top, width, CELL_H)
        pygame.draw.rect(surface, border, rect, width=1, border_radius=4)
        draw_text(
            surface, text, (rect.right - 6, rect.centery), self.fonts.small,
            color, "midright",
        )

    def _label(
        self,
        surface: pygame.Surface,
        top: int,
        *lines: str,
        color: Color = MUTED,
    ) -> None:
        """Label the row whose cells start at ``top``; several lines are
        spread evenly around the row's middle."""
        for i, line in enumerate(lines):
            dy = 16 * i - 8 * (len(lines) - 1)
            draw_text(
                surface, line, (TEXT_X, top + CELL_H // 2 + dy),
                self.fonts.small, color, "midleft",
            )

    def _column_header(
        self, surface: pygame.Surface, col: str, top: int, text: str
    ) -> None:
        """Header above the cell in column ``col`` that starts at ``top``."""
        draw_text(
            surface, text, (COLS[col] + CELL_W // 2, top - 4),
            self.fonts.small, MUTED, "midbottom",
        )

    def _draw_settings(self, surface: pygame.Surface) -> None:
        import pygame

        small, step = self.fonts.small, self.step
        # p2.d only reports, so its background is lighter than the others'.
        pygame.draw.rect(
            surface, PANEL, _box_rect("status"), border_radius=4
        )
        for name in _BOXES:
            pygame.draw.rect(
                surface, GRID, _box_rect(name), width=1, border_radius=4
            )
        for text, top in (
            ("Parameters", self.PARAMETERS_TOP),
            ("Hyper-parameters", 277),
            ("Other settings", 391),
            ("Progress monitor", 474),
        ):
            draw_text(surface, text, (COLS["true"], top), small, TEXT)

        # Parameters (p2.a): true / init / current β.
        for col in COLS:
            self._column_header(
                surface, col, self.BETA_TOPS[0], col.capitalize()
            )
        for i, top in enumerate(self.BETA_TOPS):
            self._label(surface, top, f"β{i}", color=TEXT)
            fit = _fit_number(self.true_beta[i], small, CELL_W - 12)
            self._cell(surface, "true", top, fit)
            fit = _fit_number(self.history.beta[i, step], small, CELL_W - 12)
            self._live_cell(surface, "current", top, fit)

        # Hyperparameters (p2.b) and visualization settings (p2.c).
        self._label(surface, _STEPS_TOP, "Total iterating steps")
        self._label(surface, _LR_TOP, "Learning rate")
        self._label(
            surface, _INTERVAL_TOP, "Time interval", "between steps (s)"
        )
        for f in self.fields.values():
            f.draw(surface, small)

        # Status (p2.d): where the run is, and its cost. A run that stops
        # early still shows against the number of steps requested.
        total = int(self.fields["steps"].value)
        self._column_header(surface, "init", self.STEP_TOP, "Current")
        self._label(surface, self.STEP_TOP, "Iterating step")
        self._live_cell(surface, "init", self.STEP_TOP, f"{step}/{total}")
        self._label(surface, self.COST_TOP, *self.COST_LABEL)
        self._live_cell(
            surface, "init", self.COST_TOP, f"{self._cost():.6g}"
        )

        self._sync_buttons()
        mouse = pygame.mouse.get_pos()
        for button in self.buttons.values():
            button.draw(surface, self.fonts.tiny, button.contains(mouse))

    def draw(self, surface: pygame.Surface) -> None:
        """Render the whole window."""
        surface.fill(BG)
        draw_text(
            surface, self.HEADING, (WINDOW[0] // 2, 30), self.fonts.heading,
            TEXT, "midtop",
        )
        self.scene.draw(surface, self.step)
        self._draw_settings(surface)


def run_window(make_app: Callable[[], StepApp], caption: str) -> None:
    """Open a window and run its event loop until it is closed.

    Parameters
    ----------
    make_app : callable
        Builds the app. A function rather than the app itself, because
        fonts and surfaces can only be made once pygame has started.
    caption : str
        Title of the window.
    """
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    try:
        screen = pygame.display.set_mode(WINDOW)
        pygame.display.set_caption(caption)
        app = make_app()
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
