# Sol S1t: the demo progress check downloads the LIBERO-Spatial HDF5 inside Modal (pinned, hash-verified)

Repo: this directory. **Run NOTHING locally.** Read and edit only.

The raw demos are not on the laptop (about 6.2 GB). Change `infra/modal_progress.py` so that the container
downloads them from the Hugging Face dataset `yifengzhu-hf/LIBERO-datasets`, pinned at revision
`f13aa24a3da8c43c7225569f28c562979fa0e35a`, path `libero_spatial/<task>_demo.hdf5`.
- Use `huggingface_hub.hf_hub_download` with `repo_type="dataset"`, inside the CPU container.
- Verify each file's size and sha256 against `experiments/05_comparison/libero_spatial_hdf5.sha256.txt`
  (lines: `name size sha256`, the HF LFS oids) **before reading it**. A mismatch is an error.
- Record the revision and digests in demo-progress.json.
- Keep `--demos DIR` as an optional local override. The default is the pinned HF download.
- Use enough disk/ephemeral storage for 6.2 GB. Estimate the cost (container time) for the spend guard
  reservation, and keep the existing spend guard and `assert_no_failure()` pattern.

Runner (`scripts/stage1_run.sh`, `scripts/stage1_runner.py`): `RAW_SPATIAL_DEMOS` becomes optional; when it is
unset, use the pinned download. Update docs/usage.md and the tests (mock the download; a hash mismatch → error before
reading; the revision is recorded; the submission-guard test still passes).

Report changes and tests. Run nothing.
