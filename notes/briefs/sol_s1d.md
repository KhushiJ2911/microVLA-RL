# Sol S1d: fix Astra's S1c MUST-FIXes (5)

Repo: this directory. **Run NOTHING locally.** Read and edit only; Claude runs the tests on Modal and commits.
Read notes/briefs/astra_s1c_review.md (file:line refs are there) and PLAN §1.3a/§1.4. Fix all five, each with a test
that would have failed before your fix:

1. **Seed pools are Flow-SDE by default and by requirement.**
   - `collect_pool` defaults to `--sampler flow-sde` for seed pools; practice gate decisions stay Euler.
   - A qualifying training run (RFT/RECAP/SFT-continue receipts admitted to the final test) must come from a seed
     pool whose manifest says flow-sde.
   - Both samplers stay readable.
   - Update docs/usage.md and the commands in your report.
2. **Pool-sampler parity gate on the practice lock.**
   - v1 Euler vs v1 Flow-SDE on the same 200 practice starts and the same decision noise.
   - Report both success rates and the paired table.
   - Stop (non-zero exit, failure receipt) when the |difference| exceeds 5 points.
   - Pin the precision so that both arms use identical numerics outside the single stochastic step: on CPU (the
     rollout workers are CPU) confirm that the unselected steps use the same Euler update and dtype as the Euler arm.
     If any path enables autocast for one arm and not the other, make them match, and document which precision the
     pool collection and the final evaluation use.
3. **Flow-SDE receipt validation.** Before sealing a pool receipt, validate every shard:
   - the required fields are present (observations, proposals, executed actions and counts, rewards, dones,
     sampler and checkpoint identity, group/reset/replica IDs, settled hashes, chunk seeds,
     x, y, mu_old, s2, t_index, logp_old);
   - per-decision array lengths are consistent;
   - the shard identity matches the lock job;
   - the chunk seeds equal the lock-derived seeds.
   Fail loudly otherwise. Fix the synthetic test so that it produces real fields, and add a negative test with a
   missing field.
4. **Final-test admission is bound to the frozen recipe and the practice gates.** core/evaluate.py stage-final
   admission requires, for every trained arm:
   - lr == the frozen pilot choice for its method, read from a frozen-selection file
     (experiments/05_comparison/stage1/selection.json, with its sha256 recorded) that is written once after the
     pilot;
   - the RECAP label lr and dropout equal the PLAN defaults (1e-3, 0.2) and β = 1;
   - common demo and gate-decision digests;
   - a seed in 0..7 with its locked pool;
   - passed practice gates: collapse (≥ v1 practice − 10 points), RECAP good > bad, and zero-step rollout parity.
     These come from recorded practice summaries referenced by digest.
   Any missing evidence refuses the whole final run before any spend.
5. **Gate-failure tests:** add `gate_pack` to the SimpleNamespace fixtures so the tests actually reach
   GateFailure, and assert on GateFailure specifically.

Report: what changed per item, the tests added, the updated commands. Run nothing.
