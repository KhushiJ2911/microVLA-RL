"""Rejection-sampling fine-tuning by flow matching on successful episodes.

Minimize mean(flow_loss) on retained proposals plus optional demos. Online
RFT uses recorded rollout episodes. Matched-offline RFT uses the successful
subset of RECAP's pool and supervises only the executed action prefix.

Run python -m scripts.posttrain --mode rft --base tiny:BASE --rollouts REPLAY --steps N --out OUT.
For matched RFT, run python -m infra.modal_posttrain --mode matched-rft --base tiny:BASE
--recap-run RUN --steps N --out OUT.
"""


def keep_online_episode(mode, success):
    return mode != "rft" or success


def matched_episodes(pool):
    return [episode for episode in pool if episode.success]


def matched_replay(directory):
    from methods.recap import RecapReplay

    return RecapReplay(directory, successes_only=True)
