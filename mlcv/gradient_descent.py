"""Gradient descent on a simple linear regression.

Fit ``y_hat = w * x + b`` to noisy synthetic data by minimising the mean
squared error (MSE) with full-batch gradient descent, then visualise the run
as a static matplotlib figure or as a pygame-ce animation.

Usage
-----
    python -m mlcv.gradient_descent                      # static figure
    python -m mlcv.gradient_descent --save gd.png        # save, don't show
    python -m mlcv.gradient_descent --mode animate       # pygame animation
    python -m mlcv.gradient_descent --lr 0.22            # near the edge
"""

from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import pygame

FloatArray = NDArray[np.float64]

# A loss above this is treated as divergence and the run is cut short.
_DIVERGENCE_LOSS = 1e8


# --------------------------------------------------------------------------
# Core computation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GDHistory:
    """Trajectory of a gradient-descent run.

    Attributes
    ----------
    w, b : FloatArray
        Slope and intercept at steps ``0, 1, ..., n_steps``.
    loss : FloatArray
        MSE at each step.
    grad_w, grad_b : FloatArray
        Gradient components evaluated at each step.
    lr : float
        Learning rate used for the run.
    """

    w: FloatArray
    b: FloatArray
    loss: FloatArray
    grad_w: FloatArray
    grad_b: FloatArray
    lr: float

    @property
    def n_steps(self) -> int:
        """Number of update steps actually taken."""
        return len(self.w) - 1


def make_data(
    n: int = 50,
    slope: float = 2.0,
    intercept: float = -1.0,
    noise: float = 1.0,
    x_range: tuple[float, float] = (-2.0, 4.0),
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Sample points from ``y = slope * x + intercept + N(0, noise^2)``.

    Parameters
    ----------
    n : int
        Number of points.
    slope, intercept : float
        Parameters of the true line.
    noise : float
        Standard deviation of the Gaussian noise added to ``y``.
    x_range : tuple of float
        ``x`` is drawn uniformly from this interval.
    seed : int
        Seed for the random generator.

    Returns
    -------
    x, y : FloatArray
        Arrays of shape ``(n,)``.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(*x_range, size=n)
    y = slope * x + intercept + rng.normal(0.0, noise, size=n)
    return x, y


def mse_loss(
    w: float | FloatArray,
    b: float | FloatArray,
    x: FloatArray,
    y: FloatArray,
) -> FloatArray:
    """Mean squared error of the line ``w * x + b``.

    ``w`` and ``b`` may be scalars or broadcastable arrays, so the whole loss
    surface can be evaluated on a grid in one call.

    Parameters
    ----------
    w, b : float or FloatArray
        Slope(s) and intercept(s).
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    FloatArray
        Loss with the broadcast shape of ``w`` and ``b``.

    Notes
    -----
    Expanding ``mean((w x + b - y)^2)`` gives

    .. math::

        w^2 \\overline{x^2} + 2wb\\,\\bar{x} + b^2
        - 2w\\,\\overline{xy} - 2b\\,\\bar{y} + \\overline{y^2},

    which needs only five sample moments and no ``(grid, n)`` temporary.
    """
    w = np.asarray(w, dtype=float)
    b = np.asarray(b, dtype=float)
    m_x, m_y = x.mean(), y.mean()
    m_xx, m_xy, m_yy = (x * x).mean(), (x * y).mean(), (y * y).mean()
    return (
        w * w * m_xx
        + 2.0 * w * b * m_x
        + b * b
        - 2.0 * w * m_xy
        - 2.0 * b * m_y
        + m_yy
    )


def mse_gradient(
    w: float, b: float, x: FloatArray, y: FloatArray
) -> tuple[float, float]:
    """Gradient of the MSE with respect to ``(w, b)``.

    Parameters
    ----------
    w, b : float
        Current slope and intercept.
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    tuple of float
        ``(dL/dw, dL/db) = (2 mean(r x), 2 mean(r))`` with residual
        ``r = w x + b - y``.
    """
    r = w * x + b - y
    return float(2.0 * np.mean(r * x)), float(2.0 * np.mean(r))


def run_gradient_descent(
    x: FloatArray,
    y: FloatArray,
    lr: float = 0.05,
    n_steps: int = 100,
    w0: float = -2.0,
    b0: float = 4.0,
) -> GDHistory:
    """Run full-batch gradient descent on the MSE.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
    lr : float
        Learning rate (step size).
    n_steps : int
        Number of update steps.
    w0, b0 : float
        Starting slope and intercept.

    Returns
    -------
    GDHistory
        Parameters, loss and gradient at every step. Shorter than
        ``n_steps + 1`` if the run diverged.

    Warns
    -----
    RuntimeWarning
        If the loss exceeds an internal threshold, i.e. the run diverged.
    """
    w = np.empty(n_steps + 1)
    b = np.empty(n_steps + 1)
    loss = np.empty(n_steps + 1)
    grad_w = np.empty(n_steps + 1)
    grad_b = np.empty(n_steps + 1)
    w[0], b[0] = w0, b0
    end = n_steps + 1

    for t in range(n_steps + 1):
        loss[t] = mse_loss(w[t], b[t], x, y)
        grad_w[t], grad_b[t] = mse_gradient(w[t], b[t], x, y)
        if loss[t] > _DIVERGENCE_LOSS:
            warnings.warn(
                f"Gradient descent diverged at step {t} (lr={lr}); "
                "try a smaller learning rate.",
                RuntimeWarning,
                stacklevel=2,
            )
            end = t + 1
            break
        if t < n_steps:
            w[t + 1] = w[t] - lr * grad_w[t]
            b[t + 1] = b[t] - lr * grad_b[t]

    return GDHistory(
        w=w[:end],
        b=b[:end],
        loss=loss[:end],
        grad_w=grad_w[:end],
        grad_b=grad_b[:end],
        lr=lr,
    )


def least_squares_fit(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    """Closed-form least-squares ``(slope, intercept)``, the MSE minimiser.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.

    Returns
    -------
    tuple of float
        ``(w*, b*)``.
    """
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(slope), float(intercept)


def _loss_window(
    x: FloatArray, y: FloatArray, history: GDHistory, pad: float = 0.2
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Square ``(w, b)`` window holding the path and the optimum.

    A square window plotted with equal aspect keeps the geometry honest:
    each gradient step is then visibly perpendicular to the contour lines.
    """
    w_star, b_star = least_squares_fit(x, y)
    ws = np.append(history.w, w_star)
    bs = np.append(history.b, b_star)
    w_mid = 0.5 * (ws.min() + ws.max())
    b_mid = 0.5 * (bs.min() + bs.max())
    half = 0.5 * max(np.ptp(ws), np.ptp(bs), 1.0) * (1.0 + 2.0 * pad)
    return (w_mid - half, w_mid + half), (b_mid - half, b_mid + half)


# --------------------------------------------------------------------------
# Static figure (matplotlib + seaborn)
# --------------------------------------------------------------------------


def plot_static(
    x: FloatArray,
    y: FloatArray,
    history: GDHistory,
    save_path: Path | None = None,
) -> None:
    """Three-panel summary of a gradient-descent run.

    Panels: (1) data with the fitted line at selected steps, (2) MSE contours
    over ``(w, b)`` with the descent path, (3) excess loss per step on a log
    scale.

    Parameters
    ----------
    x, y : FloatArray
        Data of shape ``(n,)``.
    history : GDHistory
        Output of :func:`run_gradient_descent`.
    save_path : Path, optional
        Write the figure here instead of opening a window.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize

    sns.set_theme(context="notebook", style="darkgrid")

    n = history.n_steps
    steps = np.arange(n + 1)
    w_star, b_star = least_squares_fit(x, y)
    loss_star = float(mse_loss(w_star, b_star, x, y))

    # One sequential hue encodes "step" in both of the first two panels; the
    # pale end is cut off so early steps stay visible on the grey grid.
    step_cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.3, 1, 256)))
    step_norm = Normalize(vmin=0, vmax=max(n, 1))
    optimum_color = "#d95f02"

    fig, (ax_fit, ax_surf, ax_loss) = plt.subplots(
        1, 3, figsize=(17, 5.4), layout="constrained"
    )

    # (1) Data and the line at log-spaced snapshots.
    snapshots = np.unique(
        np.round(np.geomspace(1, n + 1, num=8)).astype(int) - 1
    )
    xs = np.array([x.min(), x.max()])
    for t in snapshots:
        ax_fit.plot(
            xs,
            history.w[t] * xs + history.b[t],
            color=step_cmap(step_norm(t)),
            lw=2,
        )
    ax_fit.scatter(
        x, y, s=22, color="0.25", alpha=0.8, zorder=3, label="data"
    )
    ax_fit.plot(
        xs,
        w_star * xs + b_star,
        color=optimum_color,
        lw=2,
        ls="--",
        zorder=4,
        label="least squares",
    )
    ax_fit.set(title="Fitted line over steps", xlabel="x", ylabel="y")
    ax_fit.legend(loc="upper left")

    # (2) Loss surface and the descent path.
    w_range, b_range = _loss_window(x, y, history)
    W, B = np.meshgrid(
        np.linspace(*w_range, 300), np.linspace(*b_range, 300)
    )
    L = mse_loss(W, B, x, y)
    levels = np.geomspace(loss_star * 1.02, L.max(), 14)
    ax_surf.contour(W, B, L, levels=levels, colors="0.5", linewidths=0.8)
    ax_surf.plot(history.w, history.b, color="0.35", lw=1, zorder=2)
    ax_surf.scatter(
        history.w,
        history.b,
        c=steps,
        cmap=step_cmap,
        norm=step_norm,
        s=20,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    ax_surf.annotate(
        "start",
        (history.w[0], history.b[0]),
        xytext=(6, 6),
        textcoords="offset points",
    )
    ax_surf.scatter(
        [w_star],
        [b_star],
        marker="*",
        s=220,
        color=optimum_color,
        edgecolors="white",
        linewidths=0.8,
        zorder=4,
        label="minimum",
    )
    ax_surf.set(
        title="MSE contours and descent path",
        xlabel="w (slope)",
        ylabel="b (intercept)",
        xlim=w_range,
        ylim=b_range,
        aspect="equal",
    )
    ax_surf.legend(loc="upper right")
    fig.colorbar(
        ScalarMappable(norm=step_norm, cmap=step_cmap),
        ax=[ax_fit, ax_surf],
        label="step",
        shrink=0.85,
    )

    # (3) Excess loss; a straight line here means geometric convergence.
    excess = np.maximum(history.loss - loss_star, 1e-16)
    ax_loss.semilogy(steps, excess, color=step_cmap(1.0), lw=2)
    ax_loss.set(
        title="Excess loss  $L(w_t, b_t) - L^*$",
        xlabel="step",
        ylabel="excess MSE (log scale)",
    )

    fig.suptitle(
        f"Gradient descent on linear regression  "
        f"(lr={history.lr}, {n} steps; final w={history.w[-1]:.3f}, "
        f"b={history.b[-1]:.3f}; least squares w*={w_star:.3f}, "
        f"b*={b_star:.3f})"
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


# --------------------------------------------------------------------------
# Animation (pygame-ce)
# --------------------------------------------------------------------------

_WINDOW = (1280, 720)
_BG = (24, 26, 31)
_PANEL = (34, 37, 44)
_GRID = (52, 56, 66)
_MUTED = (150, 156, 168)
_TEXT = (228, 231, 236)
_DATA = (205, 210, 218)
_MODEL = (242, 142, 43)
_OPTIMUM = (236, 112, 160)
_COORD_LIMIT = 10_000  # clamp pixel coords so diverging runs can't overflow


@dataclass(frozen=True)
class _Viewport:
    """Map a data-space rectangle onto a pixel rectangle."""

    rect: tuple[int, int, int, int]  # left, top, width, height
    u_range: tuple[float, float]
    v_range: tuple[float, float]

    def to_px(self, u: float, v: float) -> tuple[int, int]:
        left, top, width, height = self.rect
        (u0, u1), (v0, v1) = self.u_range, self.v_range
        px = left + (u - u0) / (u1 - u0) * width
        py = top + (1.0 - (v - v0) / (v1 - v0)) * height
        lim = _COORD_LIMIT
        return (
            int(np.clip(round(px), -lim, lim)),
            int(np.clip(round(py), -lim, lim)),
        )


def _padded(values: FloatArray, pad: float = 0.08) -> tuple[float, float]:
    lo, hi = float(values.min()), float(values.max())
    margin = pad * max(hi - lo, 1e-9)
    return lo - margin, hi + margin


class _Scene:
    """Precomputed geometry and drawing for one gradient-descent run."""

    def __init__(
        self, x: FloatArray, y: FloatArray, history: GDHistory
    ) -> None:
        import pygame
        from matplotlib import colormaps

        self.x, self.y, self.h = x, y, history
        self.w_star, self.b_star = least_squares_fit(x, y)
        self.font = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 20)
        self.font_title = pygame.font.Font(None, 32)

        self.data_vp = _Viewport(
            (80, 80, 520, 520), _padded(x), _padded(y)
        )
        w_range, b_range = _loss_window(x, y, history)
        self.loss_vp = _Viewport((720, 80, 520, 520), w_range, b_range)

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

    # -- helpers ----------------------------------------------------------

    def _text(
        self,
        surface: pygame.Surface,
        text: str,
        pos: tuple[int, int],
        color: tuple[int, int, int] = _TEXT,
        font: pygame.font.Font | None = None,
        anchor: str = "topleft",
    ) -> None:
        img = (font or self.font).render(text, True, color)
        surface.blit(img, img.get_rect(**{anchor: pos}))

    def _axes(
        self,
        surface: pygame.Surface,
        vp: _Viewport,
        title: str,
        xlabel: str,
        ylabel: str,
        grid: bool,
    ) -> None:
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
                pygame.draw.line(surface, _GRID, (px, top), (px, rect.bottom))
            self._text(
                surface, f"{u:g}", (px, rect.bottom + 6), _MUTED,
                self.font_small, "midtop",
            )
        for v in locator.tick_values(*vp.v_range):
            if not vp.v_range[0] <= v <= vp.v_range[1]:
                continue
            _, py = vp.to_px(vp.u_range[0], v)
            if grid:
                pygame.draw.line(surface, _GRID, (left, py), (rect.right, py))
            self._text(
                surface, f"{v:g}", (left - 8, py), _MUTED,
                self.font_small, "midright",
            )
        pygame.draw.rect(surface, _GRID, rect, width=1)
        self._text(
            surface, title, (left + width // 2, top - 34), _TEXT,
            self.font_title, "midtop",
        )
        self._text(
            surface, xlabel, (left + width // 2, rect.bottom + 28), _MUTED,
            anchor="midtop",
        )
        label = pygame.transform.rotate(
            self.font.render(ylabel, True, _MUTED), 90
        )
        surface.blit(
            label, label.get_rect(midright=(left - 44, top + height // 2))
        )

    @staticmethod
    def _dashed_line(
        surface: pygame.Surface,
        color: tuple[int, int, int],
        start: tuple[int, int],
        end: tuple[int, int],
        dash: int = 10,
        width: int = 2,
    ) -> None:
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

    # -- panels -------------------------------------------------------------

    def _draw_data_panel(self, surface: pygame.Surface, step: int) -> None:
        import pygame

        vp, h = self.data_vp, self.h
        pygame.draw.rect(surface, _PANEL, vp.rect)
        self._axes(surface, vp, "Data and current fit", "x", "y", grid=True)
        surface.set_clip(pygame.Rect(vp.rect))

        x0, x1 = vp.u_range
        w, b = h.w[step], h.b[step]
        self._dashed_line(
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
        self._axes(
            surface, vp, "MSE surface over (w, b)", "w (slope)",
            "b (intercept)", grid=False,
        )
        surface.set_clip(pygame.Rect(vp.rect))

        star = vp.to_px(self.w_star, self.b_star)
        pygame.draw.circle(surface, _OPTIMUM, star, 7)
        pygame.draw.circle(surface, _BG, star, 7, 2)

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
            pygame.draw.line(surface, _TEXT, path[-1], tip, 2)
            pygame.draw.circle(surface, _TEXT, tip, 3)

        pygame.draw.circle(surface, _MODEL, path[-1], 7)
        pygame.draw.circle(surface, _TEXT, path[-1], 7, 2)
        surface.set_clip(None)

    def draw(
        self, surface: pygame.Surface, step: int, steps_per_second: float
    ) -> None:
        """Render the full frame for ``step``."""
        h = self.h
        surface.fill(_BG)
        self._draw_data_panel(surface, step)
        self._draw_loss_panel(surface, step)

        grad_norm = float(np.hypot(h.grad_w[step], h.grad_b[step]))
        stats = (
            f"step {step:>4}/{h.n_steps}    lr {h.lr:g}    "
            f"w {h.w[step]: .4f}    b {h.b[step]: .4f}    "
            f"MSE {h.loss[step]:.4f}    |grad| {grad_norm:.4f}"
        )
        self._text(surface, stats, (80, 652))
        legend = (
            "orange: current model     pink: least-squares minimum     "
            "white arrow: next step  -lr * grad"
        )
        self._text(surface, legend, (80, 680), _MUTED, self.font_small)
        keys = (
            f"space pause  |  <- -> step  |  up/down speed "
            f"({steps_per_second:g}/s)  |  r restart  |  q quit"
        )
        self._text(
            surface, keys, (_WINDOW[0] - 40, 680), _MUTED,
            self.font_small, "topright",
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
        Output of :func:`run_gradient_descent`.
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
        screen = pygame.display.set_mode(_WINDOW)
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


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point; see ``--help``."""
    parser = argparse.ArgumentParser(
        description="Visualise gradient descent on simple linear regression."
    )
    parser.add_argument(
        "--mode", choices=("static", "animate"), default="static"
    )
    parser.add_argument("--lr", type=float, default=0.05, help="step size")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--w0", type=float, default=-2.0, help="start slope")
    parser.add_argument(
        "--b0", type=float, default=4.0, help="start intercept"
    )
    parser.add_argument("--n", type=int, default=50, help="data points")
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--speed", type=float, default=8.0, help="animation steps/second"
    )
    parser.add_argument(
        "--save", type=Path, help="static mode: write figure to this path"
    )
    args = parser.parse_args(argv)

    x, y = make_data(n=args.n, noise=args.noise, seed=args.seed)
    history = run_gradient_descent(
        x, y, lr=args.lr, n_steps=args.steps, w0=args.w0, b0=args.b0
    )
    if args.mode == "static":
        plot_static(x, y, history, save_path=args.save)
    else:
        animate(x, y, history, steps_per_second=args.speed)


if __name__ == "__main__":
    main()
