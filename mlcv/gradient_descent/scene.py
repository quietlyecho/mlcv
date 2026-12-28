"""The three plot panels of the ``mlcv gd`` window.

Left: data, the true line and the current estimate with its residuals.
Middle top: RSS contours over ``(beta0, beta1)`` with the descent path.
Middle bottom: RSS per step on a log scale.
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
    dashed_line,
    draw_axes,
    draw_legend,
    draw_readout,
    draw_text,
    greys,
    legend_corner,
    legend_size,
    padded,
    readout_size,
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

# Plot areas (left, top, width, height); titles, ticks and axis labels go
# around them, filling the panels of the "Interfaces" slide.
_DATA_RECT = (73, 96, 464, 520)
_CONTOUR_RECT = (615, 96, 292, 198)
_LOSS_RECT = (615, 388, 291, 226)

# Legend entries per panel: (mark kind, colour, text).
_DATA_LEGEND = [
    ("line", ESTIMATE, "Estimate"),
    ("dashed", TRUE, "True line"),
    ("dot", DATA, "Data"),
]
_CONTOUR_LEGEND = [
    ("line", ESTIMATE, "Descent path"),
    ("dot", TRUE, "True β"),
    ("cross", MINIMUM, "RSS minimum"),
    ("arrow", TEXT, "Next step"),
]
_LOSS_LEGEND = [
    ("line", ESTIMATE, "RSS per step"),
    ("dashed", MINIMUM, "Minimum RSS"),
]
# The top-right corner holds the step/RSS readout in these two panels.
_NOT_TOPRIGHT = ("bottomleft", "topleft", "bottomright")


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
        self._place_legends()

    def _place_legends(self) -> None:
        """Pick each legend's corner once, avoiding the whole run's marks,
        so legends stay put while the animation plays."""
        import pygame

        h, fonts = self.h, self.fonts
        # The readout's box at its widest during the run, per panel.
        sizes = [
            readout_size(fonts, self._readout_lines(t))
            for t in range(h.n_steps + 1)
        ]
        readout_box = (max(w for w, _ in sizes), sizes[0][1])

        def readout_area(vp: Viewport) -> pygame.Rect:
            box = pygame.Rect((0, 0), readout_box)
            box.topright = _readout_corner(vp)
            return box

        def line_marks(
            vp: Viewport, b0: float, b1: float
        ) -> list[tuple[int, int]]:
            u0, u1 = vp.u_range
            us = np.linspace(u0, u1, 40).tolist()
            return [vp.to_px(u, b1 * u + b0) for u in us]

        vp = self.data_vp
        data_marks = [vp.to_px(xi, yi) for xi, yi in self.points]
        data_marks += line_marks(vp, *self.true_beta)
        data_marks += line_marks(vp, h.beta[0, 0], h.beta[1, 0])
        data_marks += line_marks(vp, h.beta[0, -1], h.beta[1, -1])
        self.data_legend_at = legend_corner(
            vp, legend_size(fonts, _DATA_LEGEND), data_marks,
            ("bottomleft", "topleft", "bottomright", "topright"),
        )

        vp = self.contour_vp
        contour_marks = [vp.to_px(b0, b1) for b0, b1 in h.beta.T.tolist()]
        contour_marks += [
            vp.to_px(*self.true_beta),
            vp.to_px(self.beta_star[0, 0], self.beta_star[1, 0]),
        ]
        self.contour_legend_at = legend_corner(
            vp, legend_size(fonts, _CONTOUR_LEGEND), contour_marks,
            _NOT_TOPRIGHT, [readout_area(vp)],
        )

        vp = self.loss_vp
        log_star = float(np.log10(max(self.rss_star, 1e-12)))
        u0, u1 = vp.u_range
        loss_marks = [
            vp.to_px(t, v) for t, v in enumerate(self.log_loss[0].tolist())
        ]
        loss_marks += [
            vp.to_px(u, log_star) for u in np.linspace(u0, u1, 40).tolist()
        ]
        self.loss_legend_at = legend_corner(
            vp, legend_size(fonts, _LOSS_LEGEND), loss_marks, _NOT_TOPRIGHT,
            [readout_area(vp)],
        )

    def draw(
        self, surface: pygame.Surface, step: int
    ) -> list[tuple[str, pygame.Rect]]:
        """Draw all three panels for ``step``.

        Returns
        -------
        list of (str, pygame.Rect)
            Panel titles and axis labels with the pixel area of each, so
            the caller can explain a label when the mouse is over it.
        """
        return [
            *self._draw_data(surface, step),
            *self._draw_contour(surface, step),
            *self._draw_loss(surface, step),
        ]

    def _draw_data(
        self, surface: pygame.Surface, step: int
    ) -> list[tuple[str, pygame.Rect]]:
        import pygame

        vp, h = self.data_vp, self.h
        pygame.draw.rect(surface, PANEL, vp.rect)
        labels = draw_axes(
            surface, vp, self.fonts, "Data: true line vs estimate", "x", "y",
            grid=True,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        x0, x1 = vp.u_range
        b0, b1 = h.beta[0, step], h.beta[1, step]
        t0, t1 = self.true_beta
        dashed_line(
            surface, TRUE, vp.to_px(x0, t1 * x0 + t0),
            vp.to_px(x1, t1 * x1 + t0),
        )

        # Fading trail of recent estimates, then residuals of the current one.
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        for k, t in enumerate(range(max(0, step - 8), step)):
            pygame.draw.line(
                overlay,
                (*ESTIMATE, 25 + 12 * k),
                vp.to_px(x0, h.beta[1, t] * x0 + h.beta[0, t]),
                vp.to_px(x1, h.beta[1, t] * x1 + h.beta[0, t]),
                2,
            )
        for xi, yi in self.points:
            pygame.draw.line(
                overlay, (*ESTIMATE, 90), vp.to_px(xi, yi),
                vp.to_px(xi, b1 * xi + b0), 1,
            )
        surface.blit(overlay, (0, 0))

        pygame.draw.line(
            surface, ESTIMATE, vp.to_px(x0, b1 * x0 + b0),
            vp.to_px(x1, b1 * x1 + b0), 3,
        )
        for xi, yi in self.points:
            pygame.draw.circle(surface, DATA, vp.to_px(xi, yi), 4)
        surface.set_clip(None)
        labels += draw_legend(
            surface, self.fonts, self.data_legend_at, _DATA_LEGEND
        )
        return labels

    def _draw_contour(
        self, surface: pygame.Surface, step: int
    ) -> list[tuple[str, pygame.Rect]]:
        import pygame

        vp, h = self.contour_vp, self.h
        surface.blit(self.heatmap, vp.rect[:2])
        labels = draw_axes(
            surface, vp, self.fonts, "RSS contours", "β0 (intercept)",
            "β1 (slope)", grid=False,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        pygame.draw.circle(surface, TRUE, vp.to_px(*self.true_beta), 6)
        pygame.draw.circle(surface, BG, vp.to_px(*self.true_beta), 6, 2)
        cx, cy = vp.to_px(self.beta_star[0, 0], self.beta_star[1, 0])
        for dx, dy in ((7, 7), (7, -7)):
            pygame.draw.line(
                surface, MINIMUM, (cx - dx, cy - dy), (cx + dx, cy + dy), 3
            )

        path = [vp.to_px(b0, b1) for b0, b1 in h.beta[:, : step + 1].T.tolist()]
        if len(path) > 1:
            pygame.draw.lines(surface, ESTIMATE, False, path, 2)
        for p in path[:-1]:
            pygame.draw.circle(surface, ESTIMATE, p, 2)

        # Preview of the next update, beta - lr * grad.
        if step < h.n_steps:
            nxt = h.beta[:, [step]] - h.lr * h.grad[:, [step]]  # (2, 1)
            tip = vp.to_px(nxt[0, 0], nxt[1, 0])
            pygame.draw.line(surface, TEXT, path[-1], tip, 2)
            pygame.draw.circle(surface, TEXT, tip, 3)

        pygame.draw.circle(surface, ESTIMATE, path[-1], 6)
        pygame.draw.circle(surface, TEXT, path[-1], 6, 2)
        surface.set_clip(None)
        labels += draw_legend(
            surface, self.fonts, self.contour_legend_at, _CONTOUR_LEGEND
        )
        labels += self._readout(surface, vp, step)
        return labels

    def _draw_loss(
        self, surface: pygame.Surface, step: int
    ) -> list[tuple[str, pygame.Rect]]:
        import pygame

        vp = self.loss_vp
        pygame.draw.rect(surface, PANEL, vp.rect)
        labels = draw_axes(
            surface, vp, self.fonts, "RSS per step", "Step", "RSS",
            grid=True, log_v=True,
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

        points = [vp.to_px(t, self.log_loss[0, t]) for t in range(step + 1)]
        if len(points) > 1:
            pygame.draw.lines(surface, ESTIMATE, False, points, 2)
        pygame.draw.circle(surface, ESTIMATE, points[-1], 4)
        surface.set_clip(None)
        labels += draw_legend(
            surface, self.fonts, self.loss_legend_at, _LOSS_LEGEND
        )
        labels += self._readout(surface, vp, step)
        return labels

    def _readout(
        self, surface: pygame.Surface, vp: Viewport, step: int
    ) -> list[tuple[str, pygame.Rect]]:
        """Current step and RSS, boxed in the panel's top-right corner."""
        return draw_readout(
            surface, self.fonts, _readout_corner(vp), self._readout_lines(step)
        )

    def _readout_lines(self, step: int) -> list[str]:
        return [
            f"Step: {step}/{self.h.n_steps}",
            f"RSS: {self.h.loss[0, step]:.6g}",
        ]


def _readout_corner(vp: Viewport) -> tuple[int, int]:
    """Top-right pixel of the step/RSS readout inside ``vp``."""
    left, top, width, _ = vp.rect
    return left + width - 8, top + 8
