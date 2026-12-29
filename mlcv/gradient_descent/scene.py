"""The three plot panels of the ``mlcv gd`` window.

Left (p1): data, the true line and the current estimate with its residuals.
Middle top (p3): RSS contours over ``(beta0, beta1)`` with the descent path.
Middle bottom (p4): RSS per step on a log scale.

Each panel takes the area given on the "Interfaces" slide (no outline is
drawn). Inside it, top to bottom: the title, the plot with its ticks and
axis labels, and the legend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mlcv.gradient_descent._pygame_draw import (
    BG,
    PANEL,
    TEXT,
    Color,
    Fonts,
    Viewport,
    blend,
    dashed_line,
    draw_axes,
    draw_legend,
    draw_text,
    greys,
    padded,
    polyline,
)
from mlcv.gradient_descent.core import (
    FloatArray,
    GDHistory,
    least_squares_fit,
    loss_window,
    rss_loss,
)

if TYPE_CHECKING:
    import pygame

DATA: Color = (60, 59, 56)
ESTIMATE: Color = (226, 102, 30)
TRUE: Color = (68, 103, 143)
MINIMUM: Color = TEXT
_RESIDUAL_ALPHA = 90  # opacity (of 255) of the residual lines

# Panels (left, top, width, height), sizes as on the "Interfaces" slide.
# They bound the text placement; no outline is drawn.
_DATA_PANEL = (15, 96, 500, 600)  # p1
_CONTOUR_PANEL = (524, 96, 400, 300)  # p3
_LOSS_PANEL = (524, 396, 400, 300)  # p4
# Plot areas inside them; titles, ticks and axis labels go around these.
_DATA_RECT = (70, 132, 430, 420)
# (Left edges leave room for wide tick labels such as "-4000".)
_CONTOUR_RECT = (600, 132, 320, 160)
_LOSS_RECT = (600, 432, 320, 160)
# Legends, sizes as on the slide: p1.1 450x60, p3.1 and p4.1 360x20.
_DATA_LEGEND_RECT = (40, 601, 450, 60)
_CONTOUR_LEGEND_RECT = (546, 348, 360, 20)
_LOSS_LEGEND_RECT = (546, 648, 360, 20)

# Legend entries per panel: (mark kind, colour, text).
_DATA_LEGEND = [
    ("line", ESTIMATE, "Estimate"),
    ("dashed", TRUE, "True line"),
    ("dot", DATA, "Data"),
    ("hairline", blend(ESTIMATE, PANEL, _RESIDUAL_ALPHA / 255), "Residuals"),
    ("faded", ESTIMATE, "Recent estimates"),
]
_CONTOUR_LEGEND = [
    ("line", ESTIMATE, "Descent path"),
    ("dot", TRUE, "True β"),
    ("cross", MINIMUM, "RSS min"),
    ("arrow", TEXT, "Next step"),
]
_LOSS_LEGEND = [
    ("line", ESTIMATE, "RSS per step"),
    ("dashed", MINIMUM, "RSS min"),
]


class Scene:
    """Precomputed geometry and drawing for one gradient-descent run.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n, 1)``.
    history : GDHistory
        The run to show.
    true_beta : tuple of float
        ``(beta0, beta1)`` of the line the data was drawn from.
    fonts : Fonts
        Fonts for titles, labels and ticks.
    """

    def __init__(
        self,
        x: FloatArray,
        y: FloatArray,
        history: GDHistory,
        true_beta: tuple[float, float],
        fonts: Fonts,
    ) -> None:
        import pygame

        self.h = history
        self.true_beta = true_beta
        self.fonts = fonts
        # (x, y) pairs as plain floats, for drawing.
        self.points: list[list[float]] = np.concat([x, y], axis=1).tolist()
        self.beta_star = least_squares_fit(x, y)  # (2, 1)
        self.rss_star = rss_loss(self.beta_star, x, y).item()

        self.data_vp = Viewport(_DATA_RECT, padded(x), padded(y))
        _, _, c_width, c_height = _CONTOUR_RECT
        b0_range, b1_range = loss_window(
            x, y, history, aspect=c_width / c_height
        )
        self.contour_vp = Viewport(_CONTOUR_RECT, b0_range, b1_range)

        log_loss = np.log10(np.maximum(history.loss, 1e-12))  # (1, T + 1)
        lo = min(log_loss.min(), np.log10(max(self.rss_star, 1e-12)))
        hi = max(log_loss.max(), lo + 0.5)
        margin = 0.05 * (hi - lo)
        self.log_loss = log_loss
        self.loss_vp = Viewport(
            _LOSS_RECT,
            (0.0, float(max(history.n_steps, 1))),
            (lo - margin, hi + margin),
        )

        # Banded heatmap of log-RSS: low loss is dark (a deep valley), high
        # loss is pale, and the bands read as contour lines.
        # One pixel per grid point: rows of the image run along beta0 (left
        # to right), columns along beta1 (top to bottom, so high first).
        _, _, width, height = _CONTOUR_RECT
        b0_col = np.linspace(*b0_range, width).reshape(width, 1)
        b1_row = np.linspace(b1_range[1], b1_range[0], height).reshape(
            1, height
        )
        B0, B1 = np.broadcast_arrays(b0_col, b1_row)  # (width, height)
        # (2, g): row 0 is every grid beta0, row 1 every grid beta1.
        betas = np.concat([B0.reshape(1, -1), B1.reshape(1, -1)], axis=0)
        grid_loss = rss_loss(betas, x, y).reshape(width, height)
        log_l = np.log10(np.maximum(grid_loss, 1e-12))
        t = (log_l - log_l.min()) / max(np.ptp(log_l), 1e-12)
        t = np.floor(t * 16) / 16
        self.heatmap = pygame.surfarray.make_surface(greys(0.9 - 0.75 * t))

    def draw(self, surface: pygame.Surface, step: int) -> None:
        """Draw all three panels for ``step``."""
        self._draw_data(surface, step)
        self._draw_contour(surface, step)
        self._draw_loss(surface, step)

    def _draw_data(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.data_vp, self.h
        pygame.draw.rect(surface, PANEL, vp.rect)
        draw_axes(
            surface, vp, self.fonts, "Data: true line vs estimate", "x", "y",
            grid=True, bounds=_DATA_PANEL,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        x0, x1 = vp.u_range
        b0, b1 = h.beta[0, step], h.beta[1, step]
        t0, t1 = self.true_beta
        dashed_line(
            surface, TRUE, vp.to_subpx(x0, t1 * x0 + t0),
            vp.to_subpx(x1, t1 * x1 + t0),
        )

        # Fading trail of recent estimates, then residuals of the current one.
        # The layer starts as fully transparent orange: smooth edges blend
        # with what is below them, and the default (black) would grey them.
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((*ESTIMATE, 0))
        for k, t in enumerate(range(max(0, step - 8), step)):
            pygame.draw.aaline(
                overlay,
                (*ESTIMATE, 25 + 12 * k),
                vp.to_subpx(x0, h.beta[1, t] * x0 + h.beta[0, t]),
                vp.to_subpx(x1, h.beta[1, t] * x1 + h.beta[0, t]),
                2,
            )
        for xi, yi in self.points:
            pygame.draw.line(
                overlay, (*ESTIMATE, _RESIDUAL_ALPHA), vp.to_px(xi, yi),
                vp.to_px(xi, b1 * xi + b0), 1,
            )
        surface.blit(overlay, (0, 0))

        pygame.draw.aaline(
            surface, ESTIMATE, vp.to_subpx(x0, b1 * x0 + b0),
            vp.to_subpx(x1, b1 * x1 + b0), 3,
        )
        for xi, yi in self.points:
            pygame.draw.aacircle(surface, DATA, vp.to_px(xi, yi), 4)
        surface.set_clip(None)
        draw_legend(
            surface, self.fonts.small, _DATA_LEGEND_RECT, _DATA_LEGEND,
            columns=3,
        )

    def _draw_contour(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.contour_vp, self.h
        surface.blit(self.heatmap, vp.rect[:2])
        draw_axes(
            surface, vp, self.fonts, "RSS contours", "β0 (intercept)",
            "β1 (slope)", grid=False, bounds=_CONTOUR_PANEL,
            label_font=self.fonts.small,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        pygame.draw.aacircle(surface, TRUE, vp.to_px(*self.true_beta), 6)
        pygame.draw.aacircle(surface, BG, vp.to_px(*self.true_beta), 6, 2)
        cx, cy = vp.to_px(self.beta_star[0, 0], self.beta_star[1, 0])
        for dx, dy in ((7, 7), (7, -7)):
            pygame.draw.aaline(
                surface, MINIMUM, (cx - dx, cy - dy), (cx + dx, cy + dy), 3
            )

        path = [
            vp.to_subpx(b0, b1) for b0, b1 in h.beta[:, : step + 1].T.tolist()
        ]
        polyline(surface, ESTIMATE, path)
        # One dot per pixel, however many steps share it.
        dots = [(round(px), round(py)) for px, py in path]
        for dot in set(dots[:-1]):
            pygame.draw.aacircle(surface, ESTIMATE, dot, 2)

        # Preview of the next update, beta - lr * grad.
        if step < h.n_steps:
            nxt = h.beta[:, [step]] - h.lr * h.grad[:, [step]]  # (2, 1)
            tip = vp.to_px(nxt[0, 0], nxt[1, 0])
            pygame.draw.aaline(surface, TEXT, dots[-1], tip, 2)
            pygame.draw.aacircle(surface, TEXT, tip, 3)

        pygame.draw.aacircle(surface, ESTIMATE, dots[-1], 6)
        pygame.draw.aacircle(surface, TEXT, dots[-1], 6, 2)
        surface.set_clip(None)
        draw_legend(
            surface, self.fonts.tiny, _CONTOUR_LEGEND_RECT, _CONTOUR_LEGEND
        )

    def _draw_loss(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp = self.loss_vp
        pygame.draw.rect(surface, PANEL, vp.rect)
        draw_axes(
            surface, vp, self.fonts, "RSS per step", "Step", "RSS",
            grid=True, log_v=True, bounds=_LOSS_PANEL,
            label_font=self.fonts.small,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        log_star = float(np.log10(max(self.rss_star, 1e-12)))
        left, _, width, _ = vp.rect
        _, py = vp.to_px(0.0, log_star)
        dashed_line(surface, MINIMUM, (left, py), (left + width, py), 6, 1)
        draw_text(
            surface, "Min", (left + width - 4, py - 2), self.fonts.small,
            MINIMUM, "bottomright",
        )

        log_loss = self.log_loss[0, : step + 1].tolist()
        polyline(
            surface, ESTIMATE,
            [vp.to_subpx(t, value) for t, value in enumerate(log_loss)],
        )
        pygame.draw.aacircle(surface, ESTIMATE, vp.to_px(step, log_loss[-1]), 4)
        surface.set_clip(None)
        draw_legend(surface, self.fonts.tiny, _LOSS_LEGEND_RECT, _LOSS_LEGEND)
