"""Generic pygame-ce drawing helpers: theme, viewport, text and axes.

Nothing here is specific to gradient descent. Once a second concept needs
these helpers, this module can move up to ``mlcv/`` unchanged.

pygame is imported inside each function so that importing this module does
not require pygame-ce; only drawing does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files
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
ERROR: Color = (240, 96, 96)
COORD_LIMIT = 10_000  # clamp pixel coords so huge values can't overflow

_FONT_DIR = files("mlcv") / "assets" / "fonts"
FONT_REGULAR = _FONT_DIR / "JetBrainsMonoNL-Regular.ttf"
FONT_BOLD = _FONT_DIR / "JetBrainsMonoNL-Bold.ttf"


@dataclass(frozen=True)
class Fonts:
    """The three font sizes used for body text, ticks and titles."""

    body: pygame.font.Font
    small: pygame.font.Font
    title: pygame.font.Font

    @classmethod
    def default(cls) -> Fonts:
        """Bundled JetBrains Mono; call only after ``pygame.init()``."""
        import pygame

        return cls(
            body=pygame.font.Font(FONT_REGULAR, 13),
            small=pygame.font.Font(FONT_REGULAR, 11),
            title=pygame.font.Font(FONT_BOLD, 15),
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


# Same candidates as matplotlib's MaxNLocator default.
_TICK_STEPS = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)


def nice_ticks(lo: float, hi: float, max_intervals: int = 6) -> list[float]:
    """Round tick positions inside ``[lo, hi]``.

    Parameters
    ----------
    lo, hi : float
        Axis limits.
    max_intervals : int
        Upper bound on the number of gaps between ticks.

    Returns
    -------
    list of float
        Multiples of the smallest "nice" step (one of ``_TICK_STEPS`` times
        a power of ten) that gives at most ``max_intervals`` gaps.
    """
    if not hi > lo:
        return [lo]
    raw = (hi - lo) / max_intervals
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in _TICK_STEPS if m * magnitude >= raw)
    ks = range(math.ceil(lo / step), math.floor(hi / step) + 1)
    # Multiplying integers by the step (rather than accumulating it) keeps
    # labels clean; "+ 0.0" turns -0.0 into 0.0.
    return [k * step + 0.0 for k in ks]


# ColorBrewer "Blues", the same anchors as matplotlib's Blues colormap.
_BLUES = np.array(
    [
        [int(h[i : i + 2], 16) for i in (0, 2, 4)]
        for h in (
            "f7fbff", "deebf7", "c6dbef", "9ecae1", "6baed6",
            "4292c6", "2171b5", "08519c", "08306b",
        )
    ],
    dtype=float,
)


def blues(t: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Sequential blue colormap: 0 is near-white, 1 is dark navy.

    Parameters
    ----------
    t : NDArray[np.float64]
        Values in ``[0, 1]`` of any shape; values outside are clipped.

    Returns
    -------
    NDArray[np.uint8]
        RGB colours with shape ``t.shape + (3,)``.
    """
    t = np.clip(t, 0.0, 1.0)
    # np.interp only takes 1-D lookup tables, hence 1-D anchors here.
    anchors = np.linspace(0.0, 1.0, len(_BLUES))
    rgb = [np.interp(t, anchors, _BLUES[:, c]) for c in range(3)]
    return np.stack(rgb, axis=-1).round().astype(np.uint8)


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


def wrap_text(text: str, font: pygame.font.Font, width: int) -> list[str]:
    """Split ``text`` into lines no wider than ``width`` pixels.

    Parameters
    ----------
    text : str
        Text to wrap; it is split on spaces only.
    font : pygame.font.Font
        Font used to measure the text.
    width : int
        Maximum line width in pixels.

    Returns
    -------
    list of str
        The lines, in order.
    """
    lines: list[str] = []
    for word in text.split():
        if lines and font.size(f"{lines[-1]} {word}")[0] <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def _log_ticks(lo: float, hi: float) -> list[tuple[float, str]]:
    """Ticks for an axis whose data are ``log10`` values."""
    powers = [float(p) for p in range(math.ceil(lo), math.floor(hi) + 1)]
    if len(powers) < 2:
        return [(v, f"{10.0**v:.3g}") for v in nice_ticks(lo, hi, 4)]
    stride = math.ceil(len(powers) / 6)
    return [(v, f"{10.0**v:g}") for v in powers[::stride]]


def draw_axes(
    surface: pygame.Surface,
    vp: Viewport,
    fonts: Fonts,
    title: str,
    xlabel: str,
    ylabel: str,
    grid: bool,
    log_v: bool = False,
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
    log_v : bool
        If True, the vertical data are ``log10`` values: ticks go at powers
        of ten and are labelled with the original values.
    """
    import pygame

    left, top, width, height = vp.rect
    rect = pygame.Rect(vp.rect)
    for u in nice_ticks(*vp.u_range):
        px, _ = vp.to_px(u, vp.v_range[0])
        if grid:
            pygame.draw.line(surface, GRID, (px, top), (px, rect.bottom))
        draw_text(
            surface, f"{u:g}", (px, rect.bottom + 6), fonts.small, MUTED,
            "midtop",
        )
    v_ticks = (
        _log_ticks(*vp.v_range)
        if log_v
        else [(v, f"{v:g}") for v in nice_ticks(*vp.v_range)]
    )
    widest = 0
    for v, text in v_ticks:
        _, py = vp.to_px(vp.u_range[0], v)
        if grid:
            pygame.draw.line(surface, GRID, (left, py), (rect.right, py))
        draw_text(surface, text, (left - 8, py), fonts.small, MUTED, "midright")
        widest = max(widest, fonts.small.size(text)[0])
    pygame.draw.rect(surface, GRID, rect, width=1)
    draw_text(
        surface, title, (left + width // 2, top - 32), fonts.title, TEXT,
        "midtop",
    )
    draw_text(
        surface, xlabel, (left + width // 2, rect.bottom + 26), fonts.body,
        MUTED, "midtop",
    )
    label = pygame.transform.rotate(fonts.body.render(ylabel, True, MUTED), 90)
    surface.blit(
        label,
        label.get_rect(midright=(left - 14 - widest, top + height // 2)),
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

    (x0, y0), (x1, y1) = start, end
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length  # unit direction
    for i in range(math.ceil(length / (2 * dash))):
        s = i * 2 * dash
        e = min(s + dash, length)
        a = (x0 + ux * s, y0 + uy * s)
        b = (x0 + ux * e, y0 + uy * e)
        pygame.draw.line(surface, color, a, b, width)
