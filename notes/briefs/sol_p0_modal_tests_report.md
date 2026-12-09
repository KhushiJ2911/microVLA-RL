Implemented the Modal pytest runner. It streams pytest output from one 4-CPU, 8 GiB worker with a 30-minute timeout, records the runtime-based compute estimate, and returns pytest’s exit code.

For Claude to run from the repo root:

```bash
PYTHONPATH= MICROVLA_ROOT=../Mujuco ../Mujuco/.venv/bin/python -B -m infra.modal_tests --spend-cap 25.50
```

The cap is cumulative workspace spend. The runner reserves about $0.177 using the existing spend margin. The default checkpoint and demo cache paths were absent in this checkout. Set `MICROVLA_V1` and `MICROVLA_DEMO_CACHE` to their actual paths to include those assets.

Changed [infra/modal_tests.py](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_tests.py), [infra/modal_app.py](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_app.py:96), [tests/test_modal_sources.py](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_modal_sources.py:12), and [docs/usage.md](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:19).

Verification was limited to file and diff review. No Python, pytest, or Modal job was run. The existing spend edits were left untouched.