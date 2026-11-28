"""Generic pygame-ce drawing helpers: theme, viewport, text and axes.

Nothing here is specific to gradient descent. Once a second concept needs
these helpers, this module can move up to ``mlcv/`` unchanged.

pygame is imported inside each function so that importing this module does
not require pygame-ce; only drawing does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import pygame

Color = tuple[int, int, int]

WINDOW = (1280, 720)
BG: Color = (24, 26, 31)
PANEL: Color = (34, 37, 44)
GRID: Color = (52, 56, 66)
MUTED: Color = (150, 156, 168)
TEXT: Color = (228, 231, 236)
COORD_LIMIT = 10_000  # clamp pixel coords so huge values can't overflow


@dataclass(frozen=True)
class Fonts:
    """The three font sizes used for body text, ticks and titles."""

    body: pygame.font.Font
    small: pygame.font.Font
    title: pygame.font.Font

    @classmethod
    def default(cls) -> Fonts:
        """Default fonts; call only after ``pygame.init()``."""
        import pygame

        return cls(
            body=pygame.font.Font(None, 24),
            small=pygame.font.Font(None, 20),
            title=pygame.font.Font(None, 32),
        )


@dataclass(frozen=True)
class Viewport:
    """Map a data-space rectangle onto a pixel rectangle.

    Attributes
    ----------
    rect : tuple of int
        ``(left, top, width, height)`` in pixels.
    u_range, v_range : tuple of float
        Data limits along the horizontal and vertical axes.
    """

    rect: tuple[int, int, int, int]
    u_range: tuple[float, float]
    v_range: tuple[float, float]

    def to_px(self, u: float, v: float) -> tuple[int, int]:
        """Pixel position of data point ``(u, v)``, with ``v`` pointing up."""
        left, top, width, height = self.rect
        (u0, u1), (v0, v1) = self.u_range, self.v_range
        px = left + (u - u0) / (u1 - u0) * width
        py = top + (1.0 - (v - v0) / (v1 - v0)) * height
        lim = COORD_LIMIT
        return (
            int(np.clip(round(px), -lim, lim)),
            int(np.clip(round(py), -lim, lim)),
        )


def padded(
    values: NDArray[np.float64], pad: float = 0.08
) -> tuple[float, float]:
    """``(min, max)`` of ``values`` widened by ``pad`` of their span."""
    lo, hi = float(values.min()), float(values.max())
    margin = pad * max(hi - lo, 1e-9)
    return lo - margin, hi + margin


def draw_text(
    surface: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    font: pygame.font.Font,
    color: Color = TEXT,
    anchor: str = "topleft",
) -> None:
    """Blit ``text`` with its ``anchor`` point (a pygame.Rect attribute
    name such as ``"midtop"``) placed at ``pos``."""
    img = font.render(text, True, color)
    surface.blit(img, img.get_rect(**{anchor: pos}))


def draw_axes(
    surface: pygame.Surface,
    vp: Viewport,
    fonts: Fonts,
    title: str,
    xlabel: str,
    ylabel: str,
    grid: bool,
) -> None:
    """Draw the frame, ticks, optional grid lines, title and axis labels.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface.
    vp : Viewport
        Panel to decorate.
    fonts : Fonts
        Fonts for tick labels, axis labels and the title.
    title, xlabel, ylabel : str
        Panel title and axis labels.
    grid : bool
        Whether to draw grid lines at the ticks.
    """
    import pygame
    from matplotlib.ticker import MaxNLocator

    left, top, width, height = vp.rect
    rect = pygame.Rect(vp.rect)
    locator = MaxNLocator(nbins=6)
    for u in locator.tick_values(*vp.u_range):
        if not vp.u_range[0] <= u <= vp.u_range[1]:
            continue
        px, _ = vp.to_px(u, vp.v_range[0])
        if grid:
            pygame.draw.line(surface, GRID, (px, top), (px, rect.bottom))
        draw_text(
            surface, f"{u:g}", (px, rect.bottom + 6), fonts.small, MUTED,
            "midtop",
        )
    for v in locator.tick_values(*vp.v_range):
        if not vp.v_range[0] <= v <= vp.v_range[1]:
            continue
        _, py = vp.to_px(vp.u_range[0], v)
        if grid:
            pygame.draw.line(surface, GRID, (left, py), (rect.right, py))
        draw_text(
            surface, f"{v:g}", (left - 8, py), fonts.small, MUTED,
            "midright",
        )
    pygame.draw.rect(surface, GRID, rect, width=1)
    draw_text(
        surface, title, (left + width // 2, top - 34), fonts.title, TEXT,
        "midtop",
    )
    draw_text(
        surface, xlabel, (left + width // 2, rect.bottom + 28), fonts.body,
        MUTED, "midtop",
    )
    label = pygame.transform.rotate(fonts.body.render(ylabel, True, MUTED), 90)
    surface.blit(
        label, label.get_rect(midright=(left - 44, top + height // 2))
    )


def dashed_line(
    surface: pygame.Surface,
    color: Color,
    start: tuple[int, int],
    end: tuple[int, int],
    dash: int = 10,
    width: int = 2,
) -> None:
    """Draw a dashed line from ``start`` to ``end`` (pygame has none)."""
    import pygame

    p0, p1 = np.array(start, float), np.array(end, float)
    length = float(np.hypot(*(p1 - p0)))
    if length == 0:
        return
    direction = (p1 - p0) / length
    for s in np.arange(0.0, length, 2 * dash):
        a = p0 + direction * s
        b = p0 + direction * min(s + dash, length)
        pygame.draw.line(surface, color, a, b, width)
