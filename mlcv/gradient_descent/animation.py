"""pygame-ce animation of a gradient-descent run.

Left panel: data, the current line and its residuals. Right panel: the MSE
surface over ``(w, b)`` with the descent path and a preview of the next step.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from mlcv.gradient_descent._pygame_draw import (
    BG,
    MUTED,
    PANEL,
    TEXT,
    WINDOW,
    Color,
    Fonts,
    Viewport,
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
    mse_loss,
)

if TYPE_CHECKING:
    import pygame

_DATA: Color = (205, 210, 218)
_MODEL: Color = (242, 142, 43)
_OPTIMUM: Color = (236, 112, 160)


class _Scene:
    """Precomputed geometry and drawing for one gradient-descent run."""

    def __init__(
        self, x: FloatArray, y: FloatArray, history: GDHistory
    ) -> None:
        import pygame
        from matplotlib import colormaps

        self.x, self.y, self.h = x, y, history
        self.w_star, self.b_star = least_squares_fit(x, y)
        self.fonts = Fonts.default()

        self.data_vp = Viewport((80, 80, 520, 520), padded(x), padded(y))
        w_range, b_range = loss_window(x, y, history)
        self.loss_vp = Viewport((720, 80, 520, 520), w_range, b_range)

        # Banded heatmap of log-loss: low loss is dark (a deep valley), high
        # loss is pale, and the bands read as contour lines.
        _, _, width, height = self.loss_vp.rect
        W, B = np.meshgrid(
            np.linspace(*w_range, width),
            np.linspace(b_range[1], b_range[0], height),
            indexing="ij",
        )
        log_l = np.log10(mse_loss(W, B, x, y))
        t = (log_l - log_l.min()) / max(np.ptp(log_l), 1e-12)
        t = np.floor(t * 16) / 16
        rgb = colormaps["Blues"](0.9 - 0.75 * t)[..., :3]
        self.heatmap = pygame.surfarray.make_surface(
            (rgb * 255).astype(np.uint8)
        )

    def _draw_data_panel(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.data_vp, self.h
        pygame.draw.rect(surface, PANEL, vp.rect)
        draw_axes(
            surface, vp, self.fonts, "Data and current fit", "x", "y",
            grid=True,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        x0, x1 = vp.u_range
        w, b = h.w[step], h.b[step]
        dashed_line(
            surface,
            _OPTIMUM,
            vp.to_px(x0, self.w_star * x0 + self.b_star),
            vp.to_px(x1, self.w_star * x1 + self.b_star),
        )

        # Fading trail of recent lines, then residuals of the current line.
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        for k, t in enumerate(range(max(0, step - 8), step)):
            alpha = 25 + 12 * k
            pygame.draw.line(
                overlay,
                (*_MODEL, alpha),
                vp.to_px(x0, h.w[t] * x0 + h.b[t]),
                vp.to_px(x1, h.w[t] * x1 + h.b[t]),
                2,
            )
        for xi, yi in zip(self.x, self.y):
            pygame.draw.line(
                overlay,
                (*_MODEL, 90),
                vp.to_px(xi, yi),
                vp.to_px(xi, w * xi + b),
                1,
            )
        surface.blit(overlay, (0, 0))

        pygame.draw.line(
            surface, _MODEL, vp.to_px(x0, w * x0 + b),
            vp.to_px(x1, w * x1 + b), 3,
        )
        for xi, yi in zip(self.x, self.y):
            pygame.draw.circle(surface, _DATA, vp.to_px(xi, yi), 4)
        surface.set_clip(None)

    def _draw_loss_panel(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.loss_vp, self.h
        surface.blit(self.heatmap, vp.rect[:2])
        draw_axes(
            surface, vp, self.fonts, "MSE surface over (w, b)", "w (slope)",
            "b (intercept)", grid=False,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        star = vp.to_px(self.w_star, self.b_star)
        pygame.draw.circle(surface, _OPTIMUM, star, 7)
        pygame.draw.circle(surface, BG, star, 7, 2)

        path = [vp.to_px(h.w[t], h.b[t]) for t in range(step + 1)]
        if len(path) > 1:
            pygame.draw.lines(surface, _MODEL, False, path, 2)
        for p in path[:-1]:
            pygame.draw.circle(surface, _MODEL, p, 3)

        # Preview of the next update, -lr * grad.
        if step < h.n_steps:
            tip = vp.to_px(
                h.w[step] - h.lr * h.grad_w[step],
                h.b[step] - h.lr * h.grad_b[step],
            )
            pygame.draw.line(surface, TEXT, path[-1], tip, 2)
            pygame.draw.circle(surface, TEXT, tip, 3)

        pygame.draw.circle(surface, _MODEL, path[-1], 7)
        pygame.draw.circle(surface, TEXT, path[-1], 7, 2)
        surface.set_clip(None)

    def draw(
        self, surface: pygame.Surface, step: int, steps_per_second: float
    ) -> None:
        """Render the full frame for ``step``."""
        h = self.h
        surface.fill(BG)
        self._draw_data_panel(surface, step)
        self._draw_loss_panel(surface, step)

        grad_norm = float(np.hypot(h.grad_w[step], h.grad_b[step]))
        stats = (
            f"step {step:>4}/{h.n_steps}    lr {h.lr:g}    "
            f"w {h.w[step]: .4f}    b {h.b[step]: .4f}    "
            f"MSE {h.loss[step]:.4f}    |grad| {grad_norm:.4f}"
        )
        draw_text(surface, stats, (80, 652), self.fonts.body)
        legend = (
            "orange: current model     pink: least-squares minimum     "
            "white arrow: next step  -lr * grad"
        )
        draw_text(surface, legend, (80, 680), self.fonts.small, MUTED)
        keys = (
            f"space pause  |  <- -> step  |  up/down speed "
            f"({steps_per_second:g}/s)  |  r restart  |  q quit"
        )
        draw_text(
            surface, keys, (WINDOW[0] - 40, 680), self.fonts.small, MUTED,
            "topright",
        )


def animate(
    x: FloatArray,
    y: FloatArray,
    history: GDHistory,
    steps_per_second: float = 8.0,
) -> None:
    """Play the gradient-descent run in a pygame-ce window.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
    history : GDHistory
        Output of :func:`~mlcv.gradient_descent.run_gradient_descent`.
    steps_per_second : float
        Initial playback speed.

    Notes
    -----
    Keys: space pauses/resumes, left/right step one update while paused,
    up/down change speed, r restarts, q or Esc quits.
    """
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    try:
        screen = pygame.display.set_mode(WINDOW)
        pygame.display.set_caption("mlcv - gradient descent")
        scene = _Scene(x, y, history)
        clock = pygame.time.Clock()

        step, playing, carry = 0, True, 0.0
        speed = steps_per_second
        running = True
        while running:
            dt = clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        if step == history.n_steps:
                            step = 0
                        playing = not playing
                    elif event.key == pygame.K_r:
                        step, playing, carry = 0, True, 0.0
                    elif event.key == pygame.K_RIGHT:
                        step, playing = min(step + 1, history.n_steps), False
                    elif event.key == pygame.K_LEFT:
                        step, playing = max(step - 1, 0), False
                    elif event.key == pygame.K_UP:
                        speed = min(speed * 1.5, 240.0)
                    elif event.key == pygame.K_DOWN:
                        speed = max(speed / 1.5, 0.5)

            if playing:
                carry += dt * speed
                advance = int(carry)
                carry -= advance
                step = min(step + advance, history.n_steps)
                if step == history.n_steps:
                    playing = False

            scene.draw(screen, step, speed)
            pygame.display.flip()
    finally:
        pygame.quit()
