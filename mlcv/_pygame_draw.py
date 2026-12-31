"""Generic pygame-ce drawing helpers: theme, viewport, text and axes.

Shared by every concept; nothing here is specific to one of them.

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
ACCENT: Color = (226, 102, 30)  # current estimate, focused field, hover
COORD_LIMIT = 10_000  # clamp pixel coords so huge values can't overflow

_FONT_DIR = files("mlcv") / "assets" / "fonts"
FONT_REGULAR = _FONT_DIR / "JetBrainsMonoNL-Regular.ttf"
FONT_BOLD = _FONT_DIR / "JetBrainsMonoNL-Bold.ttf"


@dataclass(frozen=True)
class Fonts:
    """Font sizes for body, ticks, titles, buttons and the heading."""

    body: pygame.font.Font
    small: pygame.font.Font
    title: pygame.font.Font
    tiny: pygame.font.Font
    heading: pygame.font.Font

    @classmethod
    def default(cls) -> Fonts:
        """Bundled JetBrains Mono; call only after ``pygame.init()``."""
        import pygame

        return cls(
            body=pygame.font.Font(FONT_REGULAR, 13),
            small=pygame.font.Font(FONT_REGULAR, 11),
            title=pygame.font.Font(FONT_BOLD, 15),
            tiny=pygame.font.Font(FONT_REGULAR, 10),
            heading=pygame.font.Font(FONT_BOLD, 18),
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
        """Whole-pixel position of data point ``(u, v)``.

        For dots and for horizontal or vertical lines, which are crispest
        on whole pixels; use ``to_subpx`` for sloped lines.
        """
        px, py = self.to_subpx(u, v)
        return round(px), round(py)

    def to_subpx(self, u: float, v: float) -> tuple[float, float]:
        """Exact position of ``(u, v)`` in pixels, ``v`` pointing up."""
        left, top, width, height = self.rect
        (u0, u1), (v0, v1) = self.u_range, self.v_range
        px = left + (u - u0) / (u1 - u0) * width
        py = top + (1.0 - (v - v0) / (v1 - v0)) * height
        lim = COORD_LIMIT
        # Plain min/max: np.clip on single numbers is ~5 µs per call, and
        # this runs for every path point on every frame.
        return min(max(px, -lim), lim), min(max(py, -lim), lim)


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
    bounds: tuple[int, int, int, int] | None = None,
    label_font: pygame.font.Font | None = None,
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
    bounds : tuple of int, optional
        ``(left, top, width, height)`` of the enclosing panel. Tick and axis
        labels are shifted inward so they never cross its edges.
    label_font : pygame.font.Font, optional
        Font for the axis names; ``fonts.body`` if not given.
    """
    import pygame

    label_font = label_font or fonts.body

    left, top, width, height = vp.rect
    rect = pygame.Rect(vp.rect)
    inside = pygame.Rect(bounds or surface.get_rect()).inflate(-8, -8)
    u_ticks = nice_ticks(*vp.u_range)
    for u, text in zip(u_ticks, _tick_texts(u_ticks), strict=True):
        px, _ = vp.to_px(u, vp.v_range[0])
        if grid:
            pygame.draw.line(surface, GRID, (px, top), (px, rect.bottom))
        tick = pygame.Rect((0, 0), fonts.small.size(text))
        tick.midtop = (px, rect.bottom + 6)
        tick.right = min(tick.right, inside.right)
        tick.left = max(tick.left, inside.left)
        draw_text(surface, text, tick.topleft, fonts.small, MUTED)
    if log_v:
        v_ticks = _log_ticks(*vp.v_range)
    else:
        v_values = nice_ticks(*vp.v_range)
        v_ticks = list(zip(v_values, _tick_texts(v_values), strict=True))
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
        surface, xlabel, (left + width // 2, rect.bottom + 26), label_font,
        MUTED, "midtop",
    )
    label = pygame.transform.rotate(label_font.render(ylabel, True, MUTED), 90)
    label_rect = label.get_rect(
        midright=(left - 14 - widest, top + height // 2)
    )
    label_rect.left = max(label_rect.left, inside.left)
    surface.blit(label, label_rect)


def _tick_texts(values: list[float]) -> list[str]:
    """Labels for one axis's ticks, kept short and in one style: if any
    plain label is over 6 characters, all use ``-1.5e5``-style notation."""
    plain = [f"{v:g}" for v in values]
    if all(len(t) <= 6 for t in plain):
        return plain
    texts = []
    for v in values:
        mantissa, exponent = f"{v:.2e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        texts.append("0" if v == 0 else f"{mantissa}e{int(exponent)}")
    return texts


def polyline(
    surface: pygame.Surface,
    color: Color,
    points: list[tuple[float, float]],
    width: int = 2,
) -> None:
    """Draw a smooth line through ``points``, inside the clip area.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface; its clip area should be set to the plot's.
    color : Color
        Line colour.
    points : list of tuple of float
        Exact pixel positions, from ``Viewport.to_subpx``; at least one.
    width : int
        Line thickness in pixels.

    Notes
    -----
    The line is drawn 4 times larger on its own layer, then shrunk, so its
    edges are smoothed once. Joining ``pygame.draw.aaline`` segments would
    smooth every joint twice, which shows as marks along a dense curve.
    """
    import pygame

    # Points under 1 px apart add nothing visible; long runs have thousands.
    kept = [points[0]]
    for point in points[1:]:
        if math.dist(kept[-1], point) >= 1.0:
            kept.append(point)
    kept.append(points[-1])

    scale = 4
    area = surface.get_clip()
    layer = pygame.Surface((area.w * scale, area.h * scale), pygame.SRCALPHA)
    layer.fill((*color, 0))  # transparent, but edges blend with ``color``
    large = [  # + 0.5: a pixel's position is its centre
        ((px - area.x + 0.5) * scale, (py - area.y + 0.5) * scale)
        for px, py in kept
    ]
    pygame.draw.lines(layer, color, False, large, width * scale)
    for point in large:  # round joints
        pygame.draw.circle(layer, color, point, width * scale / 2)
    surface.blit(pygame.transform.smoothscale(layer, area.size), area)


def dashed_line(
    surface: pygame.Surface,
    color: Color,
    start: tuple[float, float],
    end: tuple[float, float],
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
        pygame.draw.aaline(surface, color, a, b, width)


def draw_cross(
    surface: pygame.Surface,
    color: Color,
    center: tuple[int, int],
    arm: int,
    width: int,
) -> None:
    """Draw an x-shaped mark reaching ``arm`` pixels from ``center``."""
    import pygame

    x, y = center
    for dy in (arm, -arm):
        pygame.draw.aaline(
            surface, color, (x - arm, y - dy), (x + arm, y + dy), width
        )


def draw_path(
    surface: pygame.Surface,
    color: Color,
    path: list[tuple[float, float]],
    next_point: tuple[int, int] | None = None,
) -> None:
    """Draw an optimiser's path, one dot per step, and its next step.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface; its clip area should be set to the plot's.
    color : Color
        Colour of the path.
    path : list of tuple of float
        Exact pixel positions from the start to the current point, which
        gets a larger, outlined dot.
    next_point : tuple of int, optional
        Where the next step will land; no preview if not given.
    """
    import pygame

    polyline(surface, color, path)
    # One dot per pixel, however many steps share it.
    dots = [(round(px), round(py)) for px, py in path]
    for dot in set(dots[:-1]):
        pygame.draw.aacircle(surface, color, dot, 2)
    if next_point is not None:
        pygame.draw.aaline(surface, TEXT, dots[-1], next_point, 2)
        pygame.draw.aacircle(surface, TEXT, next_point, 3)
    pygame.draw.aacircle(surface, color, dots[-1], 6)
    pygame.draw.aacircle(surface, TEXT, dots[-1], 6, 2)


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
        pygame.draw.aacircle(surface, color, (x, y), 4)
    elif kind == "cross":
        draw_cross(surface, color, (x, y), arm=5, width=2)
    elif kind == "block":
        pygame.draw.rect(surface, color, (x - 10, y - 6, 20, 12))
    elif kind == "arrow":
        pygame.draw.line(surface, color, (x - 10, y), (x + 6, y), 2)
        pygame.draw.aacircle(surface, color, (x + 7, y), 3)
    elif kind == "hairline":
        pygame.draw.line(surface, color, (x, y - 6), (x, y + 6), 1)
    elif kind == "faded":
        for i, dy in enumerate((-4, 0, 4)):
            shade = blend(color, PANEL, 0.25 + 0.25 * i)
            pygame.draw.line(
                surface, shade, (x - 10, y + dy), (x + 10, y + dy), 2
            )
    else:
        raise ValueError(f"unknown legend mark: {kind!r}")


def blend(color: Color, background: Color, alpha: float) -> Color:
    """``color`` drawn at opacity ``alpha`` over ``background``."""
    return tuple(  # type: ignore[return-value]
        round(alpha * c + (1.0 - alpha) * b)
        for c, b in zip(color, background, strict=True)
    )


def draw_legend(
    surface: pygame.Surface,
    font: pygame.font.Font,
    rect: tuple[int, int, int, int],
    items: list[tuple[str, Color, str]],
    columns: int | None = None,
) -> None:
    """Draw a boxed legend filling ``rect``.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface.
    font : pygame.font.Font
        Font for the entries.
    rect : tuple of int
        ``(left, top, width, height)`` of the box, in pixels.
    items : list of (str, Color, str)
        ``(kind, color, text)`` per entry, filled row by row; ``kind`` is
        one of ``"line"``, ``"dashed"``, ``"dot"``, ``"cross"``,
        ``"block"``, ``"arrow"``, ``"hairline"``, ``"faded"``.
    columns : int, optional
        Entries per row, in equal-width cells. If not given, all entries
        go in one row, each as wide as it needs, with equal gaps of at
        most 24 px (for short, wide boxes).
    """
    import pygame

    box = pygame.Rect(rect)
    pygame.draw.rect(surface, PANEL, box)
    pygame.draw.rect(surface, GRID, box, width=1)
    pad, mark = 6, 20
    if columns is None:
        widths = [mark + 4 + font.size(t)[0] for *_, t in items]
        spare = (box.w - 2 * pad - sum(widths)) / max(len(items) - 1, 1)
        gap = min(spare, 24.0)  # few entries stay together, left-aligned
        left = float(box.left + pad)
        for (kind, color, text), w in zip(items, widths, strict=True):
            x = round(left)
            _swatch(surface, kind, color, (x + mark // 2, box.centery))
            draw_text(
                surface, text, (x + mark + 4, box.centery), font, TEXT,
                "midleft",
            )
            left += w + gap
        return
    rows = math.ceil(len(items) / columns)
    cell_w = (box.w - 2 * pad) // columns
    cell_h = (box.h - 2 * pad) / rows
    for i, (kind, color, text) in enumerate(items):
        row, col = divmod(i, columns)
        left = box.left + pad + col * cell_w
        mid_y = round(box.top + pad + (row + 0.5) * cell_h)
        _swatch(surface, kind, color, (left + mark // 2, mid_y))
        draw_text(
            surface, text, (left + mark + 6, mid_y), font, TEXT, "midleft"
        )
