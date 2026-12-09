Implemented Astra’s four requested Stage 1 audit fixes. No project commands, tests, or Modal jobs ran.

- Seed-pool receipts reject malformed or nonfinite `proposal[:m]`. Regression cases corrupt only `proposal` and check that no receipt is written.
- Analysis-seed practice enforces PLAN before Modal submission. The default is 200 starts, and pilot and sampler parity always use 200. Tests cover the default, the 100-start amendment, and refusal before submission.
- Each seed’s practice evaluation saves the five-arm evidence and exits nonzero on collapse, a failed RECAP good-versus-bad comparison, or incomplete results. The documented `set -e` loop stops before collecting or fitting the next seed.
- `locks.sha256` pins all three locks at creation, and freeze records their digests. Verification requires 60 final starts per task. Only `runs/stage1/final` is admitted, and its marker pins the arms and worker settings for resume. Analysis checks every row against the admitted checkpoint. Tests cover lock tampering, alternate output refusal, interrupted resume, and swapped seed labels.

[Audit report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s1f_report.md) · [Updated Stage 1 commands](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:109)

**Unrun verification command**

```bash
"$PY" -B -m infra.modal_tests --spend-cap "$CAP" -q \
  tests/test_recap.py tests/test_evaluate.py \
  tests/test_stage_protocols.py tests/test_stage_analysis.py
```