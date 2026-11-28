"""Command line: ``python -m mlcv.gradient_descent --help``."""

from __future__ import annotations

import argparse
from pathlib import Path

from mlcv.gradient_descent import (
    animate,
    make_data,
    plot_static,
    run_gradient_descent,
)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point; see ``--help``."""
    parser = argparse.ArgumentParser(
        prog="python -m mlcv.gradient_descent",
        description="Visualise gradient descent on simple linear regression.",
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
