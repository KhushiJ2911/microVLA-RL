# Sol P0-tests: run the test suite on Modal (no local execution)

Repo: this directory, branch phase2-comparison. You cannot write git metadata; Claude commits.

**NEW HARD RULE (from the user): run NOTHING locally.** No pytest, no python, no compileall, no imports, no model
loading. You may only read and edit files and use light shell tools (ls, cat, grep, sed, git diff). Claude runs the
tests on Modal. Your previous task (notes/briefs/sol_p0_spend.md) was stopped while it ran pytest locally. Its edits
to infra/spend.py and tests/test_spend.py are still in the tree. Leave them as they are unless you see a clear bug.
If you do, list it in your report and don't fix it silently.

## Task: `infra/modal_tests.py`
`python -m infra.modal_tests [pytest args...]` runs pytest **on Modal** against the current working tree and
streams its output. It exits with pytest's exit code.

- Image: reuse `infra.modal_app.image_for` (CPU config) so the tests see the same LIBERO, torch and mujoco stack as
  rollouts. Mount the **whole repo** (core, methods, scripts, infra, tests, pyproject.toml, experiments/*/results if
  any test reads them) at a fixed path such as /opt/microvla-rl, plus microVLA's train.py and bench/ as image_for
  already does. Mount the v1 checkpoint and the demo cache only if the environment variables MICROVLA_V1 /
  MICROVLA_DEMO_CACHE point to existing files, and set the same environment variables remotely, so that the
  checkpoint and simulator tests run instead of skipping. Install pytest in the image (pin it as in pyproject.toml).
- Container: CPU 4, memory 8 GiB, timeout 30 min, single container.
- Spend: go through `infra.spend.reserve` with `--spend-cap` (required flag, dollars) and an estimate from the
  container's CPU and memory rates × timeout. Record the measured cost with `receipt(...)` and print it at the end.
- Pass extra arguments through to pytest (e.g. `-q tests/test_spend.py`). Default `-q`.
- Remotely set PYTHONPATH to the repo root only, plus PYTEST_DISABLE_PLUGIN_AUTOLOAD=1.
- Add the new module to `tests/test_modal_sources.py` if that test enumerates Modal modules.
- Add a short section to docs/usage.md: "Running the tests (on Modal)".

## Done means
infra/modal_tests.py exists, follows the style of infra/modal_app.py and infra/modal_sft.py (read them), and has
no local side effects beyond the spend ledger and stdout. Report: the files changed, the exact command Claude
should run, and anything you were unsure about. Remember: run nothing.
