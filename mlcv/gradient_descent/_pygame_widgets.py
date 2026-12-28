"""Minimal pygame-ce widgets: a numeric input field and a push button.

pygame has no built-in widgets; these cover just what the animations need,
without adding a GUI dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mlcv.gradient_descent._pygame_draw import (
    ERROR,
    GRID,
    MUTED,
    PANEL,
    TEXT,
    Color,
    draw_text,
)

if TYPE_CHECKING:
    import pygame

_ACCENT: Color = (226, 102, 30)
_BUTTON: Color = (60, 59, 56)
_ON_ACCENT: Color = (28, 28, 26)
_ALLOWED_CHARS = set("0123456789.-+eE")


@dataclass
class NumberField:
    """A click-to-edit box holding one int or float.

    Click to focus, type, then press Enter (or click elsewhere) to commit;
    Esc cancels. An invalid entry is rejected: the field stays in edit mode
    with the text in red until it is fixed or cancelled, and the old value
    is kept.

    Attributes
    ----------
    rect : tuple of int
        ``(left, top, width, height)`` in pixels.
    value : float
        Current committed value.
    integer : bool
        Accept whole numbers only.
    lo, hi : float
        Inclusive bounds for a valid value.
    name : str
        Used in error messages.
    enabled : bool
        Whether the field can be focused and edited.
    """

    rect: tuple[int, int, int, int]
    value: float
    integer: bool = False
    lo: float = -math.inf
    hi: float = math.inf
    name: str = "value"
    enabled: bool = True
    focused: bool = field(default=False, init=False)
    text: str = field(default="", init=False)
    invalid: bool = field(default=False, init=False)

    def contains(self, pos: tuple[int, int]) -> bool:
        """Whether pixel ``pos`` lies inside the field."""
        import pygame

        return pygame.Rect(self.rect).collidepoint(pos)

    def display(self) -> str:
        """The committed value as shown in the box."""
        return str(int(self.value)) if self.integer else f"{self.value:.4g}"

    def focus(self) -> None:
        """Start editing, pre-filled with the current value."""
        self.focused, self.text, self.invalid = True, self.display(), False

    def cancel(self) -> None:
        """Stop editing and keep the old value."""
        self.focused = self.invalid = False

    def commit(self) -> str | None:
        """Store the typed value if it is valid, and stop editing.

        A rejected entry leaves the field in edit mode, marked invalid.

        Returns
        -------
        str or None
            An error message if the text was rejected, else None.
        """
        error = self._check()
        if error is None:
            value = float(self.text)
            self.value = int(value) if self.integer else value
            self.focused = False
        self.invalid = error is not None
        return error

    def _check(self) -> str | None:
        """Why the typed text is not a valid value, or None if it is."""
        try:
            value = float(self.text)
        except ValueError:
            return f"{self.name}: '{self.text}' is not a number"
        if not math.isfinite(value):
            return f"{self.name}: must be finite"
        if self.integer and value != int(value):
            return f"{self.name}: must be a whole number"
        if not self.lo <= value <= self.hi:
            return f"{self.name}: must be between {self.lo:g} and {self.hi:g}"
        return None

    def edit(self, event: pygame.event.Event) -> bool:
        """Apply a key press to the text being typed.

        Parameters
        ----------
        event : pygame.event.Event
            A ``KEYDOWN`` event.

        Returns
        -------
        bool
            True if the key was used for editing.
        """
        import pygame

        if event.key == pygame.K_BACKSPACE:
            self.text, self.invalid = self.text[:-1], False
            return True
        if event.unicode and event.unicode in _ALLOWED_CHARS:
            self.text, self.invalid = self.text + event.unicode, False
            return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        """Draw the box, its text and, while editing, a caret."""
        import pygame

        rect = pygame.Rect(self.rect)
        if self.enabled:
            pygame.draw.rect(surface, PANEL, rect, border_radius=4)
            border = _ACCENT if self.focused else MUTED
        else:
            border = GRID  # a faint outline: still a box, but read-only
        if self.invalid:
            border = ERROR
        pygame.draw.rect(surface, border, rect, width=1, border_radius=4)
        text = self.text if self.focused else self.display()
        color = (ERROR if self.invalid else TEXT) if self.enabled else MUTED
        right = (rect.right - 8, rect.centery)
        # Clip, so a long entry can't spill over the neighbouring labels.
        previous = surface.get_clip()
        surface.set_clip(rect.inflate(-4, -2))
        draw_text(surface, text, right, font, color, "midright")
        surface.set_clip(previous)
        if self.focused:
            x = rect.right - 6
            pygame.draw.line(
                surface, border, (x, rect.top + 4), (x, rect.bottom - 4), 2
            )


@dataclass
class Button:
    """A clickable rectangle with a text label.

    Attributes
    ----------
    rect : tuple of int
        ``(left, top, width, height)`` in pixels.
    label : str
        Text shown on the button; ``"\\n"`` starts a new line.
    primary : bool
        Filled dark grey (the main action) rather than outlined.
    enabled : bool
        Whether clicking does anything; disabled buttons are greyed out.
    """

    rect: tuple[int, int, int, int]
    label: str
    primary: bool = False
    enabled: bool = True

    def contains(self, pos: tuple[int, int]) -> bool:
        """Whether pixel ``pos`` lies inside an enabled button."""
        import pygame

        return self.enabled and pygame.Rect(self.rect).collidepoint(pos)

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        hovered: bool = False,
    ) -> None:
        """Draw the button; hovering an enabled one turns it accent orange."""
        import pygame

        rect = pygame.Rect(self.rect)
        hovered = hovered and self.enabled
        if hovered:
            fill, border, ink = _ACCENT, _ACCENT, _ON_ACCENT
        elif not self.enabled:
            fill, border, ink = PANEL, GRID, MUTED
        elif self.primary:
            fill, border, ink = _BUTTON, _BUTTON, PANEL
        else:
            fill, border, ink = PANEL, MUTED, TEXT
        pygame.draw.rect(surface, fill, rect, border_radius=6)
        pygame.draw.rect(surface, border, rect, width=1, border_radius=6)
        lines = self.label.split("\n")
        step = font.get_linesize()
        top = rect.centery - step * (len(lines) - 1) // 2
        for i, line in enumerate(lines):
            draw_text(
                surface, line, (rect.centerx, top + step * i), font, ink,
                "center",
            )
