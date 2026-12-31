"""Options for ``mlcv logreg``, the logistic-regression animation."""

from __future__ import annotations

import argparse

from mlcv.logistic_regression.animation import animate
from mlcv.logistic_regression.core import make_data

SUMMARY = "Fitting a logistic regression with two inputs"
DESCRIPTION = (
    "Gradient ascent fitting P(y = 1) = sigmoid(beta0 + beta1 * x1 + "
    "beta2 * x2) to two classes of points by maximising the log-likelihood."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add this concept's options to ``parser``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The ``logreg`` subcommand's parser.
    """
    start = parser.add_argument_group(
        "starting settings (also editable in the window before Start)"
    )
    start.add_argument(
        "--beta0", type=float, default=-2.0, help="initial intercept"
    )
    start.add_argument(
        "--beta1", type=float, default=-1.0, help="initial coefficient of x1"
    )
    start.add_argument(
        "--beta2", type=float, default=-1.0, help="initial coefficient of x2"
    )
    start.add_argument(
        "--steps", type=int, default=100, help="number of updates"
    )
    start.add_argument(
        "--lr", type=float, default=0.003, help="learning rate"
    )
    start.add_argument(
        "--interval", type=float, default=0.1,
        help="seconds between steps (also editable while paused)",
    )

    data = parser.add_argument_group("data")
    data.add_argument(
        "--true-beta0", type=float, default=0.5, help="true intercept"
    )
    data.add_argument(
        "--true-beta1", type=float, default=1.5, help="true coefficient of x1"
    )
    data.add_argument(
        "--true-beta2", type=float, default=-1.5, help="true coefficient of x2"
    )
    data.add_argument(
        "--n", type=int, default=100, help="number of data points"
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
    true_beta = (args.true_beta0, args.true_beta1, args.true_beta2)
    x, y = make_data(args.n, *true_beta, seed=args.seed)
    animate(
        x,
        y,
        true_beta=true_beta,
        beta_init=(args.beta0, args.beta1, args.beta2),
        n_steps=args.steps,
        lr=args.lr,
        interval=args.interval,
    )
