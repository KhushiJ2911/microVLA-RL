**PASS**

On an interrupted Stage 1 final, the evaluator holds the results lock while it checks every committed audit clip, including v1, against its recorded SHA-256 digest. A missing or corrupt clip raises an error naming the file before the Modal collector is called. [core/evaluate.py:385](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/core/evaluate.py:385) · [core/stage_audit.py:28](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/core/stage_audit.py:28)

The regression test leaves starts pending, deletes or corrupts the committed v1 clip, and asserts zero new submissions and zero spend reservations. The intact-resume test checks that all ten starts finish with only seven new submissions. [tests/test_evaluate.py:541](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_evaluate.py:541) · [tests/test_evaluate.py:606](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_evaluate.py:606)

Static inspection found no new in-scope defect. No project code, tests, or Modal jobs ran.