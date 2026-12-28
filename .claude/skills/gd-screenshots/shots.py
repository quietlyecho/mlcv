"""Drive the ``mlcv gd`` window headlessly and save one PNG per UI state.

Usage, from the repository root::

    .venv/bin/python .claude/skills/gd-screenshots/shots.py .tmp/shots

No window opens: SDL's "dummy" video driver draws into memory. Input is
simulated by handing synthetic pygame events to the app's ``handle``, and
time is fast-forwarded with ``update(seconds)``.

This drives the internal ``_App`` class directly, so it does not exercise
the command line or the real event loop; see ``SKILL.md`` for a smoke test
of those.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

# Make the repository importable however this script is launched.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pygame

from mlcv.gradient_descent._pygame_draw import WINDOW
from mlcv.gradient_descent.animation import _INFO_RECT, _App
from mlcv.gradient_descent.core import make_data

TRUE_BETA = (-1.0, 2.0)


def new_app(n_steps: int = 100, lr: float = 0.001) -> _App:
    """An app with the default data, start (4, -2) and 0.1 s interval."""
    x, y = make_data()
    return _App(x, y, TRUE_BETA, 4.0, -2.0, n_steps, lr, 0.1)


def click(app: _App, pos: tuple[int, int]) -> None:
    """Simulate a left click at pixel ``pos``."""
    event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)
    app.handle(event)


def key(app: _App, k: int, uni: str = "") -> None:
    """Simulate pressing key ``k`` (``uni`` is the typed character)."""
    event = pygame.event.Event(pygame.KEYDOWN, key=k, unicode=uni, mod=0)
    app.handle(event)


def center(rect: tuple[int, int, int, int]) -> tuple[int, int]:
    """Centre pixel of a ``(left, top, width, height)`` rectangle."""
    return pygame.Rect(rect).center


def main() -> None:
    """Render every UI state into the output directory given on the CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="directory for the PNGs")
    out: Path = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    pygame.init()
    screen = pygame.display.set_mode(WINDOW)
    real_mouse = pygame.mouse.get_pos
    pygame.mouse.get_pos = lambda: (0, 0)  # keep the mouse off the buttons

    def shot(app: _App, name: str) -> None:
        app.draw(screen)
        pygame.image.save(screen, out / f"{name}.png")
        print(f"{name}: state={app.state.name} step={app.step} "
              f"error={app.error!r}")

    app = new_app()
    shot(app, "1_ready")

    click(app, center(app.fields["lr"].rect))
    key(app, pygame.K_BACKSPACE)
    key(app, ord("0"), "0")
    shot(app, "2_editing")
    key(app, pygame.K_RETURN)
    shot(app, "3_invalid")

    app = new_app()
    click(app, center(app.buttons["play"].rect))
    app.update(2.05)
    key(app, pygame.K_p)
    shot(app, "4_paused")
    key(app, pygame.K_p)
    app.update(20.0)
    shot(app, "5_done")

    app = new_app(n_steps=300, lr=0.005)
    click(app, center(app.buttons["play"].rect))
    app.update(100.0)
    shot(app, "6_diverged")

    app = new_app()
    pygame.mouse.get_pos = lambda: center(app.buttons["play"].rect)
    shot(app, "7_hover")

    app = new_app()
    click(app, center(app.buttons["play"].rect))
    app.update(2.05)
    key(app, pygame.K_p)
    title = dict(app.scene.draw(screen, app.step))["RSS contours"]
    pygame.mouse.get_pos = lambda: title.center
    shot(app, "8_help")

    # The explanation stays while the mouse moves into the info box.
    pygame.mouse.get_pos = lambda: center(_INFO_RECT)
    shot(app, "9_help_sticky")

    pygame.mouse.get_pos = real_mouse
    pygame.quit()


if __name__ == "__main__":
    main()
