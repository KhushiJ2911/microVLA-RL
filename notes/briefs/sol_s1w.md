# Sol S1w: demo-progress disk request rejected by Modal (do NOT run anything: no pytest, python, modal)
pilot-a failed at demo-progress (runs/stage1/logs/demo-progress.log, runs/stage1/failure.json):
`modal.exception.InvalidError: Function disk request out of bounds: 32768 MiB. Must be between 524288 and 3145728 MiB.`
Raised server-side at FunctionCreate (infra/modal_progress.py:137, EPHEMERAL_DISK_MIB = 32 GiB). No compute ran.
Fix, robustly and minimally:
1. Do NOT request ephemeral_disk (a >=512 GiB request is wasteful and may be billed). Use the default container disk.
2. Make the in-Modal audit not depend on a large disk: process the ten HDF5 files one at a time
   (download one -> verify size+sha256 against the manifest -> replay/score -> delete) so peak usage is ~one file,
   if the current structure allows this without changing any reported number, digest or receipt semantics.
   Before each download, check shutil.disk_usage on the download dir against that file's manifest size + margin
   and fail with a clear error (recorded through the existing failure path) instead of a partial write.
   Pinned-evidence reuse (S1u) and the report fields must be unchanged. Update the docs/usage.md sentence about
   "32 GiB of ephemeral disk" and the spend-guard reservation text only if they change.
3. Audit EVERY Modal resource argument in the repo (all @app.function / .function(...) / Sandbox / cls kwargs: gpu,
   cpu, memory, ephemeral_disk, timeout, max_containers, retries, volumes, secrets, region, etc.) against the
   installed SDK at ~/.local/share/uv/tools/modal/lib/python3.12/site-packages/modal (read its validation code and
   any documented server bounds there). List each call site + values + verdict in the report. Fix any out-of-bounds.
4. Add a static test that no Modal call site passes ephemeral_disk (or, if you keep one, that it is in bounds).
Write notes/briefs/sol_s1w_report.md (<=250 words, include the table from 3 as a compact list).
