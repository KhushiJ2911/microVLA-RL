Stage 1 final resume now verifies every committed audit clip’s digest under the results lock before collection. A missing or damaged clip raises an error naming the file before any new Modal submissions. [core/evaluate.py](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/core/evaluate.py:385)

Added regression cases for a missing or corrupted committed v1 clip with starts still pending. Both assert zero new submissions and spend reservations. The existing intact-resume test checks that only the seven pending starts are submitted. [Regression tests](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_evaluate.py:541) · [Intact resume test](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_evaluate.py:577)

No project code, tests, or Modal jobs were run.