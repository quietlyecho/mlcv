"""The plots of the ``mlcv logreg`` window.

Left (p1): the data, the decision boundary and the estimated P(y = 1).
Middle top (p3): the log-likelihood over ``(beta1, beta2)``.
Middle bottom (p4): the log-likelihood per step.
Right (p2.e, below the settings): the ROC curve.

The log-likelihood has three parameters, so p3 can only show a slice of it:
``beta1`` and ``beta2`` vary, while ``beta0`` stays at its current value,
which is in the panel's title. The slice therefore changes at every step.
Two things follow:

- The slice's darkest spot is not at the maximum-likelihood estimate (MLE)
  until ``beta0`` gets there too.
- The next step is perpendicular to the contours shown, but earlier parts
  of the path need not be: they were taken on other slices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mlcv._geometry import equal_scale_window
from mlcv._pygame_draw import (
    ACCENT,
    BG,
    GRID,
    MUTED,
    PANEL,
    TEXT,
    Color,
    Fonts,
    Viewport,
    blend,
    dashed_line,
    draw_axes,
    draw_cross,
    draw_legend,
    draw_path,
    draw_text,
    greys,
    padded,
    polyline,
)
from mlcv.logistic_regression.core import (
    FloatArray,
    LogRegHistory,
    area_under_curve,
    design_matrix,
    log_likelihood,
    max_likelihood_fit,
    roc_curve,
    sigmoid,
)

if TYPE_CHECKING:
    import pygame

CLASS_0: Color = (189, 10, 10)
CLASS_1: Color = (48, 91, 171)
ESTIMATE: Color = ACCENT
TRUE: Color = TEXT  # not gd's blue, which would read as class 1 here
MAXIMUM: Color = TEXT
_SHADE = 0.3  # opacity of a class's colour where its probability is 1

# Panels (left, top, width, height), sizes as on the "Interfaces" slide.
# They bound the text placement; no outline is drawn.
_DATA_PANEL = (15, 96, 500, 600)  # p1
_CONTOUR_PANEL = (524, 96, 400, 300)  # p3
_LIK_PANEL = (524, 396, 400, 300)  # p4
# Plot areas inside them; titles, ticks and axis labels go around these.
_DATA_RECT = (70, 132, 430, 420)
_CONTOUR_RECT = (600, 132, 320, 160)
_LIK_RECT = (600, 432, 320, 160)
_ROC_RECT = (1045, 603, 75, 75)
# Legends: p1.1, p3.1 and p4.1.
_DATA_LEGEND_RECT = (40, 601, 450, 60)
_CONTOUR_LEGEND_RECT = (546, 348, 360, 20)
_LIK_LEGEND_RECT = (546, 648, 360, 20)

# Legend entries per panel: (mark kind, colour, text).
_DATA_LEGEND = [
    ("line", ESTIMATE, "Est. boundary"),
    ("dashed", TRUE, "True boundary"),
    ("faded", ESTIMATE, "Recent estimates"),
    ("dot", CLASS_0, "y = 0"),
    ("dot", CLASS_1, "y = 1"),
    ("block", blend(CLASS_1, PANEL, _SHADE), "Est. P(y=1) > 0.5"),
]
_CONTOUR_LEGEND = [
    ("line", ESTIMATE, "Ascent path"),
    ("dot", TRUE, "True β"),
    ("arrow", TEXT, "Next step"),
]
_LIK_LEGEND = [("line", ESTIMATE, "Log-likelihood per step")]

# Points at which p3 evaluates the log-likelihood, along beta1 and beta2;
# pixels in between are interpolated, as every pixel would take ~90 ms.
_COARSE = (81, 41)


def _log10_cost(log_lik: FloatArray) -> FloatArray:
    """``log10(-log_lik)``: tells values near the maximum apart, which look
    all the same on a linear scale."""
    return np.log10(np.maximum(-log_lik, 1e-12))


def _interpolation_matrix(n_out: int, n_in: int) -> FloatArray:
    """``(n_out, n_in)`` weights that stretch ``n_in`` evenly spaced values
    to ``n_out``: each row mixes the two nearest ones linearly."""
    position = np.linspace(0.0, n_in - 1.0, n_out).reshape(n_out, 1)
    nodes = np.arange(n_in).reshape(1, n_in)
    return np.maximum(1.0 - np.abs(position - nodes), 0.0)


class Scene:
    """Precomputed geometry and drawing for one logistic-regression run.

    Parameters
    ----------
    x : FloatArray
        Inputs of shape ``(n, 2)``.
    y : FloatArray
        Classes of shape ``(n, 1)``.
    history : LogRegHistory
        The run to show.
    true_beta : tuple of float
        ``(beta0, beta1, beta2)`` the data was drawn from.
    fonts : Fonts
        Fonts for titles, labels and ticks.

    Attributes
    ----------
    auc : float or None
        Area under the ROC curve at the step last drawn; None if the data
        hold only one class.
    """

    def __init__(
        self,
        x: FloatArray,
        y: FloatArray,
        history: LogRegHistory,
        true_beta: tuple[float, float, float],
        fonts: Fonts,
    ) -> None:
        self.x, self.y = x, y
        self.h = history
        self.true_beta = np.array([true_beta]).T  # (3, 1)
        self.fonts = fonts
        # (x1, x2, y) as plain floats, for drawing.
        self.points: list[list[float]] = np.concat([x, y], axis=1).tolist()
        self.beta_star = max_likelihood_fit(x, y)  # (3, 1) or None
        found = self.beta_star is not None
        self.best = (
            log_likelihood(self.beta_star, x, y) if found else history.log_lik
        ).max().item()

        x1, x2 = x[:, [0]], x[:, [1]]
        self.data_vp = Viewport(_DATA_RECT, padded(x1), padded(x2))

        # The path, and the MLE if there is one, projected on (beta1, beta2).
        shown = [history.beta] + ([self.beta_star] if found else [])
        _, _, c_width, c_height = _CONTOUR_RECT
        b1_range, b2_range = equal_scale_window(
            np.concat(shown, axis=1)[1:, :], aspect=c_width / c_height
        )
        self.contour_vp = Viewport(_CONTOUR_RECT, b1_range, b2_range)
        self._set_colour_scale()

        lo, hi = history.log_lik.min().item(), self.best
        span = max(hi - lo, 0.5)
        self.lik_vp = Viewport(
            _LIK_RECT,
            (0.0, float(max(history.n_steps, 1))),
            (lo - 0.05 * span, hi + 0.15 * span),  # room for "Max" on top
        )
        self._prepared: int | None = None  # step the images below are for

    def _set_colour_scale(self) -> None:
        """Fix p3's lightest and darkest values for the whole run, so that
        a shade means the same log-likelihood in every slice.

        The darkest is the value at the MLE. Without an MLE it is the best
        value on the path, and anything better is just as dark.

        The log-likelihood is concave, so over the box of all slices its
        lowest value, the lightest, is at one of the 8 corners.
        """
        b0 = self.h.beta[[0], :]
        corners = np.meshgrid(
            [b0.min(), b0.max()],
            self.contour_vp.u_range,
            self.contour_vp.v_range,
        )
        corners = np.stack(corners).reshape(3, 8)
        lowest = log_likelihood(corners, self.x, self.y)
        self.darkest = _log10_cost(np.array([[self.best]])).item()
        self.lightest = _log10_cost(lowest).max().item()

    # -- images that change with the step ------------------------------------

    def _prepare(self, step: int) -> None:
        """Compute what depends on ``step``, once rather than every frame."""
        if step == self._prepared:
            return
        beta = self.h.beta[:, [step]]
        self.shading = self._probability_image(beta)
        self.slice = self._slice_image(beta[0, 0])
        score = np.matmul(design_matrix(self.x), beta)
        self.roc = roc_curve(score, self.y)
        self.auc = None if self.roc is None else area_under_curve(self.roc)
        self._prepared = step

    def _probability_image(self, beta: FloatArray) -> pygame.Surface:
        """P(y = 1) over p1: red where low, blue where high, blank at ½."""
        import pygame

        _, _, width, height = _DATA_RECT
        # One value per 2 x 2 pixels, then enlarged: 4 times less to compute.
        w, h = width // 2, height // 2
        x1 = np.linspace(*self.data_vp.u_range, w).reshape(w, 1)
        x2 = np.linspace(*self.data_vp.v_range[::-1], h).reshape(1, h)
        b0, b1, b2 = beta[:, 0].tolist()
        p = sigmoid(b0 + b1 * x1 + b2 * x2)[:, :, np.newaxis]  # (w, h, 1)
        # Any colour is a (1, 1, 3) array here, to broadcast over the image.
        red, blue, blank = np.array([[[CLASS_0]], [[CLASS_1]], [[PANEL]]])
        opacity = _SHADE * np.abs(2.0 * p - 1.0)
        rgb = blank + opacity * (np.where(p > 0.5, blue, red) - blank)
        image = pygame.surfarray.make_surface(rgb.round().astype(np.uint8))
        return pygame.transform.smoothscale(image, (width, height))

    def _slice_image(self, b0: float) -> pygame.Surface:
        """Banded heatmap of the log-likelihood over p3 at this ``beta0``:
        high is dark, and the bands read as contour lines."""
        import pygame

        _, _, width, height = _CONTOUR_RECT
        w, h = _COARSE
        # Rows run along beta1 (left to right), columns along beta2 (top to
        # bottom, so high first), as pygame images do.
        b1 = np.linspace(*self.contour_vp.u_range, w).reshape(w, 1)
        b2 = np.linspace(*self.contour_vp.v_range[::-1], h).reshape(1, h)
        grid = np.stack(np.broadcast_arrays(b0, b1, b2))  # (3, w, h)
        log_lik = log_likelihood(grid.reshape(3, w * h), self.x, self.y)
        coarse = _log10_cost(log_lik).reshape(w, h)
        fine = np.linalg.multi_dot([
            _interpolation_matrix(width, w),
            coarse,
            _interpolation_matrix(height, h).T,
        ])
        t = (fine - self.darkest) / max(self.lightest - self.darkest, 1e-12)
        t = np.floor(t * 16) / 16
        return pygame.surfarray.make_surface(greys(0.9 - 0.75 * t))

    # -- drawing -------------------------------------------------------------

    def draw(self, surface: pygame.Surface, step: int) -> None:
        """Draw all the plots for ``step``."""
        self._prepare(step)
        self._draw_data(surface, step)
        self._draw_contour(surface, step)
        self._draw_log_lik(surface, step)

    def _boundary(
        self, beta: FloatArray
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Ends, in pixels, of the line where P(y = 1) = ½.

        That is where ``beta0 + w^T x = 0`` with ``w = (beta1, beta2)^T``.
        The line is drawn from its point nearest the centre of p1, far enough
        both ways to cross the panel. None if it is too far away to cross
        the panel, or if ``w = 0`` (P(y = 1) is then the same everywhere).
        """
        vp = self.data_vp
        limits = np.array([vp.u_range, vp.v_range])  # (2, 2)
        centre = limits.mean(axis=1, keepdims=True)  # (2, 1)
        diagonal = np.linalg.norm(np.diff(limits, axis=1))
        b0, w = beta[0, 0], beta[1:, :]
        length = np.linalg.norm(w)
        if length == 0.0:
            return None
        normal = w / length  # unit vector across the line
        distance = b0 / length + np.matmul(normal.T, centre).item()
        if abs(distance) > diagonal:
            return None
        nearest = centre - distance * normal
        along = np.array([[-normal[1, 0]], [normal[0, 0]]])
        start, end = nearest - diagonal * along, nearest + diagonal * along
        return vp.to_subpx(*start[:, 0]), vp.to_subpx(*end[:, 0])

    def _draw_data(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.data_vp, self.h
        surface.blit(self.shading, vp.rect[:2])
        draw_axes(
            surface, vp, self.fonts, "Data: true vs estimated boundary",
            "x1", "x2", grid=True, bounds=_DATA_PANEL,
        )
        surface.set_clip(pygame.Rect(vp.rect))
        for x1, x2, y in self.points:
            color = CLASS_1 if y == 1.0 else CLASS_0
            pygame.draw.aacircle(surface, color, vp.to_px(x1, x2), 4)

        if (ends := self._boundary(self.true_beta)) is not None:
            dashed_line(surface, TRUE, *ends)
        # Fading trail of recent estimates. The layer starts as transparent
        # orange, not black, so that smooth edges don't turn grey.
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((*ESTIMATE, 0))
        for k, t in enumerate(range(max(0, step - 8), step)):
            if (ends := self._boundary(h.beta[:, [t]])) is not None:
                pygame.draw.aaline(overlay, (*ESTIMATE, 25 + 12 * k), *ends, 2)
        surface.blit(overlay, (0, 0))
        if (ends := self._boundary(h.beta[:, [step]])) is not None:
            pygame.draw.aaline(surface, ESTIMATE, *ends, 3)
        surface.set_clip(None)
        draw_legend(
            surface, self.fonts.small, _DATA_LEGEND_RECT, _DATA_LEGEND,
            columns=3,
        )

    def _draw_contour(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, beta = self.contour_vp, self.h.beta
        surface.blit(self.slice, vp.rect[:2])
        draw_axes(
            surface, vp, self.fonts,
            f"Log-likelihood at β0 = {beta[0, step]:.3g}", "β1", "β2",
            grid=False, bounds=_CONTOUR_PANEL, label_font=self.fonts.small,
        )
        surface.set_clip(pygame.Rect(vp.rect))
        true = vp.to_px(self.true_beta[1, 0], self.true_beta[2, 0])
        pygame.draw.aacircle(surface, TRUE, true, 6)
        pygame.draw.aacircle(surface, BG, true, 6, 2)
        legend = list(_CONTOUR_LEGEND)
        if self.beta_star is not None:
            mle = vp.to_px(self.beta_star[1, 0], self.beta_star[2, 0])
            draw_cross(surface, MAXIMUM, mle, arm=7, width=3)
            legend.insert(2, ("cross", MAXIMUM, "MLE"))

        path = [
            vp.to_subpx(b1, b2) for b1, b2 in beta[1:, : step + 1].T.tolist()
        ]
        tip = None
        if step < self.h.n_steps:
            tip = vp.to_px(beta[1, step + 1], beta[2, step + 1])
        draw_path(surface, ESTIMATE, path, tip)
        surface.set_clip(None)
        draw_legend(surface, self.fonts.tiny, _CONTOUR_LEGEND_RECT, legend)

    def _draw_log_lik(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp = self.lik_vp
        pygame.draw.rect(surface, PANEL, vp.rect)
        draw_axes(
            surface, vp, self.fonts, "Log-likelihood per step", "Step",
            "Log-likelihood", grid=True, bounds=_LIK_PANEL,
            label_font=self.fonts.small,
        )
        surface.set_clip(pygame.Rect(vp.rect))
        legend = list(_LIK_LEGEND)
        if self.beta_star is not None:
            left, _, width, _ = vp.rect
            _, py = vp.to_px(0.0, self.best)
            dashed_line(surface, MAXIMUM, (left, py), (left + width, py), 6, 1)
            draw_text(
                surface, "Max", (left + width - 4, py - 2), self.fonts.small,
                MAXIMUM, "bottomright",
            )
            legend.append(("dashed", MAXIMUM, "Maximum (at the MLE)"))

        values = self.h.log_lik[0, : step + 1].tolist()
        polyline(
            surface, ESTIMATE,
            [vp.to_subpx(t, value) for t, value in enumerate(values)],
        )
        pygame.draw.aacircle(surface, ESTIMATE, vp.to_px(step, values[-1]), 4)
        surface.set_clip(None)
        draw_legend(surface, self.fonts.tiny, _LIK_LEGEND_RECT, legend)

    def draw_roc(self, surface: pygame.Surface) -> None:
        """Draw the ROC curve of the step last drawn, inside p2.e.

        The plot is too small for ``draw_axes``, so it has just its two
        limits and the axis names.
        """
        import pygame

        vp = Viewport(_ROC_RECT, (0.0, 1.0), (0.0, 1.0))
        rect, tiny = pygame.Rect(_ROC_RECT), self.fonts.tiny
        pygame.draw.rect(surface, BG, rect)
        pygame.draw.rect(surface, GRID, rect, width=1)
        for value in (0, 1):
            _, py = vp.to_px(0.0, value)
            draw_text(surface, f"{value}", (rect.left - 5, py), tiny, MUTED,
                      "midright")
        draw_text(
            surface, "False positive rate", (rect.centerx, rect.bottom + 2),
            tiny, MUTED, "midtop",
        )
        for text, dy in (("True positive", -7), ("rate", 7)):
            draw_text(
                surface, text, (rect.left - 8, rect.centery + dy), tiny,
                MUTED, "midright",
            )
        dashed_line(surface, MUTED, rect.bottomleft, rect.topright, 3, 1)
        if self.roc is not None:
            surface.set_clip(rect.inflate(4, 4))  # the curve hugs the edges
            polyline(
                surface, ESTIMATE,
                [vp.to_subpx(u, v) for u, v in self.roc.T.tolist()],
            )
            surface.set_clip(None)
