# Sol S1u: Astra S1t (1 MUST-FIX)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1t_review.md.

Before **either** reuse path can skip the demo audit (adopting a report, or skipping via a matching receipt), the
`demo-progress.json` must record:
- the pinned repository and revision;
- all ten manifest names, sizes and sha256 values, equal to experiments/05_comparison/libero_spatial_hdf5.sha256.txt.

Otherwise the audit must rerun. Update the runner fixture to emit a pinned report, and add a regression test: legacy
(pre-S1t) evidence → the audit reruns and is not reused. Report changes and tests. Run nothing.
