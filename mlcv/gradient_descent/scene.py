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
    blues,
    dashed_line,
    draw_axes,
    draw_text,
    padded,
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

DATA: Color = (205, 210, 218)
ESTIMATE: Color = (242, 142, 43)
TRUE: Color = (236, 112, 160)
MINIMUM: Color = (255, 255, 255)

_DATA_RECT = (80, 70, 470, 560)
_CONTOUR_RECT = (660, 70, 260, 260)
_LOSS_RECT = (660, 410, 260, 220)


class Scene:
    """Precomputed geometry and drawing for one gradient-descent run.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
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

        self.x, self.y, self.h = x, y, history
        self.true_beta = true_beta
        self.fonts = fonts
        self.b0_star, self.b1_star = least_squares_fit(x, y)
        self.rss_star = float(rss_loss(self.b0_star, self.b1_star, x, y))

        self.data_vp = Viewport(_DATA_RECT, padded(x), padded(y))
        b0_range, b1_range = loss_window(x, y, history)
        self.contour_vp = Viewport(_CONTOUR_RECT, b0_range, b1_range)

        log_loss = np.log10(np.maximum(history.loss, 1e-12))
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
        _, _, width, height = _CONTOUR_RECT
        B0, B1 = np.meshgrid(
            np.linspace(*b0_range, width),
            np.linspace(b1_range[1], b1_range[0], height),
            indexing="ij",
        )
        log_l = np.log10(np.maximum(rss_loss(B0, B1, x, y), 1e-12))
        t = (log_l - log_l.min()) / max(np.ptp(log_l), 1e-12)
        t = np.floor(t * 16) / 16
        self.heatmap = pygame.surfarray.make_surface(blues(0.9 - 0.75 * t))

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
            grid=True,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        x0, x1 = vp.u_range
        b0, b1 = h.beta0[step], h.beta1[step]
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
                vp.to_px(x0, h.beta1[t] * x0 + h.beta0[t]),
                vp.to_px(x1, h.beta1[t] * x1 + h.beta0[t]),
                2,
            )
        for xi, yi in zip(self.x, self.y):
            pygame.draw.line(
                overlay, (*ESTIMATE, 90), vp.to_px(xi, yi),
                vp.to_px(xi, b1 * xi + b0), 1,
            )
        surface.blit(overlay, (0, 0))

        pygame.draw.line(
            surface, ESTIMATE, vp.to_px(x0, b1 * x0 + b0),
            vp.to_px(x1, b1 * x1 + b0), 3,
        )
        for xi, yi in zip(self.x, self.y):
            pygame.draw.circle(surface, DATA, vp.to_px(xi, yi), 4)
        surface.set_clip(None)

    def _draw_contour(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.contour_vp, self.h
        surface.blit(self.heatmap, vp.rect[:2])
        draw_axes(
            surface, vp, self.fonts, "RSS contours", "β0 (intercept)",
            "β1 (slope)", grid=False,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        pygame.draw.circle(surface, TRUE, vp.to_px(*self.true_beta), 6)
        pygame.draw.circle(surface, BG, vp.to_px(*self.true_beta), 6, 2)
        cx, cy = vp.to_px(self.b0_star, self.b1_star)
        for dx, dy in ((7, 7), (7, -7)):
            pygame.draw.line(
                surface, MINIMUM, (cx - dx, cy - dy), (cx + dx, cy + dy), 3
            )

        path = [vp.to_px(h.beta0[t], h.beta1[t]) for t in range(step + 1)]
        if len(path) > 1:
            pygame.draw.lines(surface, ESTIMATE, False, path, 2)
        for p in path[:-1]:
            pygame.draw.circle(surface, ESTIMATE, p, 2)

        # Preview of the next update, -lr * grad.
        if step < h.n_steps:
            tip = vp.to_px(
                h.beta0[step] - h.lr * h.grad_beta0[step],
                h.beta1[step] - h.lr * h.grad_beta1[step],
            )
            pygame.draw.line(surface, TEXT, path[-1], tip, 2)
            pygame.draw.circle(surface, TEXT, tip, 3)

        pygame.draw.circle(surface, ESTIMATE, path[-1], 6)
        pygame.draw.circle(surface, TEXT, path[-1], 6, 2)
        surface.set_clip(None)

    def _draw_loss(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp = self.loss_vp
        pygame.draw.rect(surface, PANEL, vp.rect)
        draw_axes(
            surface, vp, self.fonts, "RSS per step", "step", "RSS",
            grid=True, log_v=True,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        log_star = float(np.log10(max(self.rss_star, 1e-12)))
        left, _, width, _ = vp.rect
        _, py = vp.to_px(0.0, log_star)
        dashed_line(surface, MINIMUM, (left, py), (left + width, py), 6, 1)
        draw_text(
            surface, "min", (left + width - 4, py - 2), self.fonts.small,
            MINIMUM, "bottomright",
        )

        points = [vp.to_px(t, self.log_loss[t]) for t in range(step + 1)]
        if len(points) > 1:
            pygame.draw.lines(surface, ESTIMATE, False, points, 2)
        pygame.draw.circle(surface, ESTIMATE, points[-1], 4)
        surface.set_clip(None)
