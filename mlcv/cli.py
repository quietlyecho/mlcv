"""The ``mlcv`` command: ``mlcv <concept> [options]``, e.g. ``mlcv gd``."""

from __future__ import annotations

import argparse
from types import ModuleType

from mlcv.gradient_descent import cli as gd_cli
from mlcv.logistic_regression import cli as logreg_cli

# One row per concept: subcommand, its aliases, and a module that provides
# SUMMARY, DESCRIPTION, add_arguments(parser) and run(args).
_CONCEPTS: list[tuple[str, list[str], ModuleType]] = [
    ("gd", ["gradient-descent"], gd_cli),
    ("logreg", ["logistic-regression"], logreg_cli),
]


def _concept_list() -> str:
    """The git-style list of concepts shown by ``mlcv --help``."""
    width = max(len(name) for name, _, _ in _CONCEPTS) + 4
    rows = [
        f"   {name:<{width}}{concept.SUMMARY}" for name, _, concept in _CONCEPTS
    ]
    return "These are the concepts you can visualize:\n" + "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``mlcv`` command.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        prog="mlcv",
        usage="%(prog)s [-h] <concept> [options]",
        description=(
            "Machine Learning Concept Visualizer: interactive "
            "animations of ML concepts.\n\n" + _concept_list()
        ),
        epilog="See 'mlcv <concept> --help' for a concept's options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # The list above replaces argparse's own, so hide that one.
    subparsers = parser.add_subparsers(
        metavar="<concept>", required=True, help=argparse.SUPPRESS
    )
    for name, aliases, concept in _CONCEPTS:
        # Each subcommand for a concept
        sub = subparsers.add_parser(
            name,
            aliases=aliases,
            prog=f"mlcv {name}",
            description=concept.DESCRIPTION,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        concept.add_arguments(sub)
        sub.set_defaults(run=concept.run)

    args = parser.parse_args(argv)
    args.run(args)
