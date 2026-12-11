# S2e — tests timeout
The Modal test suite (infra/modal_tests.py) now takes >30 min (last full run 1676 s; the A7 run hit TIMEOUT=1800 s, runs/stage1/failure.json). Change TIMEOUT to 60 * 60 in infra/modal_tests.py only. If any test or doc asserts the 30-minute value or the test spend reservation, update it consistently. Do NOT run anything locally. Reply with the diff summary.
