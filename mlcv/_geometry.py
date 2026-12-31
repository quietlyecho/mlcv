"""Plot-window geometry shared by the concepts (NumPy only)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def equal_scale_window(
    points: NDArray[np.float64], pad: float = 0.2, aspect: float = 1.0
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis limits that hold ``points``, with the same scale on both axes.

    Parameters
    ----------
    points : NDArray[np.float64]
        Shape ``(2, k)``: one point per column; row 0 is the horizontal
        axis, row 1 the vertical.
    pad : float
        Margin on each side, as a fraction of the larger span; a span
        under 1 counts as 1.
    aspect : float
        Width / height of the panel the window is drawn in. The window
        gets the same shape, widened along the longer side.

    Returns
    -------
    u_range, v_range : tuple of float
        ``(low, high)`` limits whose lengths are in the ratio ``aspect``.
    """
    lo = points.min(axis=1, keepdims=True)  # (2, 1)
    hi = points.max(axis=1, keepdims=True)
    mid = 0.5 * (lo + hi)
    half = 0.5 * max((hi - lo).max().item(), 1.0) * (1.0 + 2.0 * pad)
    half_u, half_v = half * max(aspect, 1.0), half / min(aspect, 1.0)
    u_mid, v_mid = mid[0, 0].item(), mid[1, 0].item()
    return (u_mid - half_u, u_mid + half_u), (v_mid - half_v, v_mid + half_v)
