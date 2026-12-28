---
name: gd-screenshots
description: Render headless screenshots of every `mlcv gd` window state
  (ready, editing, invalid input, paused, done, diverged, button hover,
  glossary help box) and smoke-test the real CLI path. Use when asked to
  screenshot, check, or visually verify the gradient-descent UI, e.g. after
  colour, font or layout changes.
---

# Screenshots of the `mlcv gd` window

## Render all states

From the repository root:

```sh
.venv/bin/python .claude/skills/gd-screenshots/shots.py .tmp/shots
```

This writes `1_ready.png` … `9_help_sticky.png` to `.tmp/shots/` (gitignored)
and prints the app state behind each one. No window opens: SDL's "dummy"
video driver draws into memory.

| File | State |
|---|---|
| `1_ready.png` | defaults, before Start |
| `2_editing.png` | learning-rate field focused, text being edited |
| `3_invalid.png` | learning rate 0 committed: error message shown |
| `4_paused.png` | paused at step 20 of 100 |
| `5_done.png` | run finished |
| `6_diverged.png` | `lr = 0.005`: run stops early as diverged |
| `7_hover.png` | ready, mouse over the start (p) button |
| `8_help.png` | paused, mouse over "RSS contours": glossary box shown |
| `9_help_sticky.png` | then mouse moved into the info box: text stays |

Then look at the PNGs (Claude: read them with the image-reading tool) and
check that every element stays legible and distinguishable.

## Smoke-test the real CLI path

`shots.py` builds the internal `_App` directly, so it skips argument
parsing and the real event loop. Also run the actual entry point,
headlessly, closing the window as soon as it opens:

```sh
SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 .venv/bin/python -c "
import sys, pygame
import mlcv.gradient_descent.animation as anim
orig = anim._App.__init__
def init(self, *a, **k):
    orig(self, *a, **k)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
anim._App.__init__ = init
from mlcv.cli import main
sys.argv = ['mlcv', 'gd']
main()
print('CLI path ok')
"
```

Add options after `'gd'` in `sys.argv` to test them, e.g.
`'--err-sd', '0'`.

## Maintenance

`shots.py` uses internals of `mlcv/gradient_descent/animation.py`:
`_App(...)`'s constructor arguments, `app.fields[...]`, `app.buttons[...]`,
`handle`, `update`, `draw`, `state`, `step` and `error`. If those change,
update the script to match.
