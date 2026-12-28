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
BG: Color = (236, 234, 229)
PANEL: Color = (247, 246, 242)
GRID: Color = (216, 213, 206)
MUTED: Color = (101, 99, 93)
TEXT: Color = (38, 38, 36)
ERROR: Color = (161, 29, 43)
COORD_LIMIT = 10_000  # clamp pixel coords so huge values can't overflow

_FONT_DIR = files("mlcv") / "assets" / "fonts"
FONT_REGULAR = _FONT_DIR / "JetBrainsMonoNL-Regular.ttf"
FONT_BOLD = _FONT_DIR / "JetBrainsMonoNL-Bold.ttf"


@dataclass(frozen=True)
class Fonts:
    """The font sizes used for body text, ticks, titles and button labels."""

    body: pygame.font.Font
    small: pygame.font.Font
    title: pygame.font.Font
    tiny: pygame.font.Font

    @classmethod
    def default(cls) -> Fonts:
        """Bundled JetBrains Mono; call only after ``pygame.init()``."""
        import pygame

        return cls(
            body=pygame.font.Font(FONT_REGULAR, 13),
            small=pygame.font.Font(FONT_REGULAR, 11),
            title=pygame.font.Font(FONT_BOLD, 15),
            tiny=pygame.font.Font(FONT_REGULAR, 10),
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


_GREYS = np.array(
    [
        [int(h[i : i + 2], 16) for i in (0, 2, 4)]
        for h in ("f6f5f2", "d4d1c9", "8c8981")
    ],
    dtype=float,
)


def greys(t: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Sequential warm-grey colormap: 0 is off-white, 1 is mid grey.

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
    anchors = np.linspace(0.0, 1.0, len(_GREYS))
    rgb = [np.interp(t, anchors, _GREYS[:, c]) for c in range(3)]
    return np.stack(rgb, axis=-1).round().astype(np.uint8)


def draw_text(
    surface: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    font: pygame.font.Font,
    color: Color = TEXT,
    anchor: str = "topleft",
) -> pygame.Rect:
    """Blit ``text`` with its ``anchor`` point (a pygame.Rect attribute
    name such as ``"midtop"``) placed at ``pos``; return where it went."""
    img = font.render(text, True, color)
    rect = img.get_rect(**{anchor: pos})
    surface.blit(img, rect)
    return rect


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
) -> list[tuple[str, pygame.Rect]]:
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

    Returns
    -------
    list of (str, pygame.Rect)
        The title and axis labels with the pixel area each occupies.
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
    title_rect = draw_text(
        surface, title, (left + width // 2, top - 32), fonts.title, TEXT,
        "midtop",
    )
    xlabel_rect = draw_text(
        surface, xlabel, (left + width // 2, rect.bottom + 26), fonts.body,
        MUTED, "midtop",
    )
    label = pygame.transform.rotate(fonts.body.render(ylabel, True, MUTED), 90)
    ylabel_rect = label.get_rect(
        midright=(left - 14 - widest, top + height // 2)
    )
    surface.blit(label, ylabel_rect)
    return [(title, title_rect), (xlabel, xlabel_rect), (ylabel, ylabel_rect)]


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


def _swatch(
    surface: pygame.Surface, kind: str, color: Color, mid: tuple[int, int]
) -> None:
    """Draw a 20 px legend mark of ``kind`` centred at ``mid``."""
    import pygame

    x, y = mid
    if kind == "line":
        pygame.draw.line(surface, color, (x - 10, y), (x + 10, y), 3)
    elif kind == "dashed":
        dashed_line(surface, color, (x - 10, y), (x + 10, y), 4, 2)
    elif kind == "dot":
        pygame.draw.circle(surface, color, (x, y), 4)
    elif kind == "cross":
        for dy in (5, -5):
            pygame.draw.line(
                surface, color, (x - 5, y - dy), (x + 5, y + dy), 2
            )
    elif kind == "arrow":
        pygame.draw.line(surface, color, (x - 10, y), (x + 6, y), 2)
        pygame.draw.circle(surface, color, (x + 7, y), 3)
    else:
        raise ValueError(f"unknown legend mark: {kind!r}")


_LEGEND_PAD, _LEGEND_MARK = 8, 20


def legend_size(
    fonts: Fonts, items: list[tuple[str, Color, str]]
) -> tuple[int, int]:
    """``(width, height)`` in pixels of :func:`draw_legend`'s box."""
    row = fonts.small.get_linesize() + 4
    text_w = max(fonts.small.size(t)[0] for *_, t in items)
    width = 2 * _LEGEND_PAD + _LEGEND_MARK + 8 + text_w
    return width, 2 * _LEGEND_PAD + row * len(items) - 4


def legend_corner(
    vp: Viewport,
    size: tuple[int, int],
    marks: list[tuple[int, int]],
    corners: tuple[str, ...] = ("bottomleft", "topleft", "bottomright"),
    avoid: list[pygame.Rect] | None = None,
) -> tuple[int, int]:
    """Top-left pixel for a legend box in the emptiest corner of ``vp``.

    Corners are tried in order and the first one covering the fewest
    ``marks`` (pixel positions of plotted data) wins, so the earlier
    corners are preferred on ties, like matplotlib's ``loc="best"``.
    A corner whose box would overlap a rectangle in ``avoid`` is used only
    if every corner does.

    Parameters
    ----------
    vp : Viewport
        Panel the legend goes in.
    size : tuple of int
        ``(width, height)`` of the legend box.
    marks : list of tuple of int
        Pixel positions the legend should avoid covering.
    corners : tuple of str
        Candidate corners, as pygame.Rect attribute names.
    avoid : list of pygame.Rect, optional
        Other boxes in the panel, such as a readout, not to overlap.

    Returns
    -------
    tuple of int
        The legend's top-left pixel.
    """
    import pygame

    inner = pygame.Rect(vp.rect).inflate(-16, -16)
    best, best_score = None, (math.inf, math.inf)
    for corner in corners:
        box = pygame.Rect((0, 0), size)
        setattr(box, corner, getattr(inner, corner))
        clash = box.inflate(8, 8).collidelist(avoid or []) != -1
        count = sum(box.inflate(8, 8).collidepoint(p) for p in marks)
        if (clash, count) < best_score:
            best, best_score = box.topleft, (clash, count)
    assert best is not None
    return best


def draw_legend(
    surface: pygame.Surface,
    fonts: Fonts,
    topleft: tuple[int, int],
    items: list[tuple[str, Color, str]],
) -> list[tuple[str, pygame.Rect]]:
    """Draw a boxed legend whose top-left corner is at ``topleft``.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface.
    fonts : Fonts
        ``fonts.small`` is used for the entries.
    topleft : tuple of int
        Pixel position of the box's top-left corner, e.g. from
        :func:`legend_corner`.
    items : list of (str, Color, str)
        ``(kind, color, text)`` per entry, top to bottom; ``kind`` is one
        of ``"line"``, ``"dashed"``, ``"dot"``, ``"cross"``, ``"arrow"``.

    Returns
    -------
    list of (str, pygame.Rect)
        Each entry's text with the pixel area it occupies.
    """
    import pygame

    pad, mark, row = _LEGEND_PAD, _LEGEND_MARK, fonts.small.get_linesize() + 4
    box = pygame.Rect(topleft, legend_size(fonts, items))
    # Slightly see-through, so data under the legend stays faintly visible.
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    backing.fill((*PANEL, 225))
    surface.blit(backing, box)
    pygame.draw.rect(surface, GRID, box, width=1)
    labels = []
    for i, (kind, color, text) in enumerate(items):
        mid_y = box.top + pad + row * i + (row - 4) // 2
        _swatch(surface, kind, color, (box.left + pad + mark // 2, mid_y))
        rect = draw_text(
            surface, text, (box.left + pad + mark + 8, mid_y), fonts.small,
            TEXT, "midleft",
        )
        labels.append((text, rect))
    return labels


def readout_size(fonts: Fonts, lines: list[str]) -> tuple[int, int]:
    """``(width, height)`` in pixels of :func:`draw_readout`'s box."""
    pad, row = 8, fonts.small.get_linesize() + 2
    width = 2 * pad + max(fonts.small.size(t)[0] for t in lines)
    return width, 2 * pad + row * len(lines) - 2


def draw_readout(
    surface: pygame.Surface,
    fonts: Fonts,
    topright: tuple[int, int],
    lines: list[str],
) -> list[tuple[str, pygame.Rect]]:
    """Draw ``lines`` in a small box whose top-right corner is at
    ``topright``; return each line with the pixel area it occupies."""
    import pygame

    pad, row = 8, fonts.small.get_linesize() + 2
    box = pygame.Rect((0, 0), readout_size(fonts, lines))
    box.topright = topright
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    backing.fill((*PANEL, 225))
    surface.blit(backing, box)
    pygame.draw.rect(surface, GRID, box, width=1)
    return [
        (t, draw_text(
            surface, t, (box.left + pad, box.top + pad + row * i), fonts.small
        ))
        for i, t in enumerate(lines)
    ]
