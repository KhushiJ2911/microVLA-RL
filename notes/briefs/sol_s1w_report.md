# Sol S1w

FunctionCreate rejected 32,768 MiB against 524,288–3,145,728 MiB. Demo-progress now uses default disk, checks manifest bytes plus 128 MiB, and verifies, replays, and deletes each download before the next. Failures use the existing Stage 1 recorder. Static guard added. Inspection only.

**Modal 1.6.4 audit** · CPU cores / memory MiB / timeout seconds. Pass denotes SDK inspection of configured values. Disk, volumes, network filesystems, region, cloud, and unlisted options use defaults. Eight image-backed functions, zero Sandbox or `cls` sites.

- 2/3072/2400 or 4800, stage memory 6144 by default, vector benchmark 8/12288. CPU or T4/L4, max containers 40 (benchmark 2), configurable, serialized, single-use. Pass. [Rollout](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_app.py:285)
- 4/6144/3600, L4/T4/A10G, optional W&B secret, serialized, single-use. Pass. [SFT](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_sft.py:154)
- 4/6144/3600, L4/T4/A10G, optional W&B secret outside Stage 1, serialized. Pass. [GPU posttrain](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_posttrain.py:416)
- 4/6144/3600, serialized. Pass. [DSRL](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_posttrain.py:548)
- 2/3072/600 or 1800, HTTP via `HF_HUB_DISABLE_XET=1`, serialized. Pass after disk removal. [Demo-progress](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_progress.py:152)
- 4/8192/1800, max containers 1, retries 0, optional fixture paths in env, serialized, single-use, `include_source=False`. Pass. [Tests](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_tests.py:107)
- 1/512/60. Pass. [Power](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_power.py:24)
- 1/2048/120, W&B secret, retries 0, serialized. Pass. [W&B](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_wandb.py:52)

The SDK serializes disk without a numeric bounds check. The range comes from the pilot failure. Other verdicts cover resource encoding, GPU names, timeout types, autoscaling, retry policies, mounts, and secret types.
