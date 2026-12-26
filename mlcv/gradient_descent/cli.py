"""Options for ``mlcv gd``, the gradient-descent animation."""

from __future__ import annotations

import argparse

from mlcv.gradient_descent.animation import animate
from mlcv.gradient_descent.core import make_data

SUMMARY = "Gradient descent on a simple linear regression"
DESCRIPTION = (
    "Gradient descent fitting y = beta1 * x + beta0 to noisy data by "
    "minimising the residual sum of squares (RSS)."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add this concept's options to ``parser``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The ``gd`` subcommand's parser.
    """
    # Argument group `start`
    start = parser.add_argument_group(
        "starting settings (also editable in the window before Start)"
    )
    start.add_argument(
        "--beta0", type=float, default=4.0, help="initial intercept"
    )
    start.add_argument(
        "--beta1", type=float, default=-2.0, help="initial slope"
    )
    start.add_argument(
        "--steps", type=int, default=100, help="number of updates"
    )
    start.add_argument(
        "--lr", type=float, default=0.001, help="learning rate"
    )
    start.add_argument(
        "--interval", type=float, default=0.1,
        help="seconds between steps (also editable while paused)",
    )

    # Argument group related to ground truth (data, true params)
    data = parser.add_argument_group("data")
    data.add_argument(
        "--true-beta0", type=float, default=-1.0, help="true intercept"
    )
    data.add_argument(
        "--true-beta1", type=float, default=2.0, help="true slope"
    )
    data.add_argument(
        "--n", type=int, default=50, help="number of data points"
    )
    data.add_argument(
        "--err-sd", type=float, default=1.0, help="noise standard deviation"
    )
    data.add_argument(
        "--seed", type=int, default=0, help="random seed"
    )


def run(args: argparse.Namespace) -> None:
    """Generate the data and open the animation window.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options from :func:`add_arguments`.
    """
    x, y = make_data(
        n=args.n,
        beta0=args.true_beta0,
        beta1=args.true_beta1,
        err_sd=args.err_sd,
        seed=args.seed,
    )
    animate(
        x,
        y,
        true_beta=(args.true_beta0, args.true_beta1),
        beta0_init=args.beta0,
        beta1_init=args.beta1,
        n_steps=args.steps,
        lr=args.lr,
        interval=args.interval,
    )
