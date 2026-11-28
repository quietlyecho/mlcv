"""Static three-panel figure of a gradient-descent run (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mlcv.gradient_descent.core import (
    FloatArray,
    GDHistory,
    least_squares_fit,
    loss_window,
    mse_loss,
)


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
        Output of :func:`~mlcv.gradient_descent.run_gradient_descent`.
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
    w_range, b_range = loss_window(x, y, history)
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
