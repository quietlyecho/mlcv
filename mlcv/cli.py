"""The ``mlcv`` command: ``mlcv <concept> [options]``, e.g. ``mlcv gd``."""

from __future__ import annotations

import argparse
from types import ModuleType

from mlcv.gradient_descent import cli as gradient_descent_cli

# One row per concept: subcommand, its aliases, and a module that provides
# DESCRIPTION, add_arguments(parser) and run(args).
_CONCEPTS: list[tuple[str, list[str], ModuleType]] = [
    ("gd", ["gradient-descent"], gradient_descent_cli),
]


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``mlcv`` command.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        prog="mlcv",
        description="Machine Learning Concept Visualizer: interactive "
        "animations of ML concepts.",
    )
    subparsers = parser.add_subparsers(
        title="concepts", metavar="CONCEPT", required=True
    )
    for name, aliases, concept in _CONCEPTS:
        sub = subparsers.add_parser(
            name,
            aliases=aliases,
            help=concept.DESCRIPTION,
            description=concept.DESCRIPTION,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        concept.add_arguments(sub)
        sub.set_defaults(run=concept.run)

    args = parser.parse_args(argv)
    args.run(args)
