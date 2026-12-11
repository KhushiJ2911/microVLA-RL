"""A synthetic successful hold on the smoke worker, isolated from all policy outcomes."""
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np

from core import envs, protocols as p, rollout, stage_audit


DIRECTORY = "strict-diagnostic"
VIDEO = "videos/hold.mp4"
METHOD = "synthetic-hold"


def exercise(shard_id, worker, source):
    """Supply deterministic terminal geometry to the production hold, scorer and encoder."""
    import av

    from methods.progress import GOAL_BOWL, GOAL_PLATE

    held = []

    def render(*, width, height, camera_name):
        # A growing bar distinguishes this diagnostic from actual rollout footage.
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[height // 3:2 * height // 3, :width * len(held) // envs.SUCCESS_HOLD_STEPS, 1] = 255
        return frame

    geoms = {"bowl": 0, "left": 1, "right": 2}
    model = SimpleNamespace(geom_name2id=geoms.__getitem__, body_id2name=lambda _: GOAL_BOWL)
    data = SimpleNamespace(body_xpos=np.array([[0., 0., .03], [0., 0., 0.]]),
                           body_xmat=np.eye(3)[None], ncon=0, get_body_xvelp=lambda _: np.zeros(3))
    sim = SimpleNamespace(data=data, model=model, render=render)
    gripper = SimpleNamespace(important_geoms=dict(left_finger=["left"], right_finger=["right"]))
    domain = SimpleNamespace(sim=sim, done=True, ignore_done=False, obj_body_id={GOAL_BOWL: 0, GOAL_PLATE: 1},
                             objects_dict={GOAL_BOWL: SimpleNamespace(contact_geoms=["bowl"])},
                             robots=[SimpleNamespace(eef_site_id=0, gripper=gripper)])
    libero = SimpleNamespace(env=domain, sim=sim, step=held.append, check_success=lambda: True)
    env = SimpleNamespace(num_envs=1, use_async_envs=False, call=lambda _: (1,), metadata=dict(render_fps=10),
                          _envs=[SimpleNamespace(init_state_id=0, _env=libero)])
    reader = envs.progress_reader(env)
    frames = []
    action = np.ones(7, dtype=np.float32)
    trace, strict = rollout.score_success_hold(env, action, None, frames, reader)
    if (len(held) != envs.SUCCESS_HOLD_STEPS or len(frames) != len(held)
            or any(np.any(step[:-1]) or step[-1] != action[-1] for step in held)):
        raise ValueError("Invalid diagnostic hold execution")
    # The same predicate with finger contact must fail the strict scorer.
    data.ncon, data.contact = 1, [SimpleNamespace(geom1=0, geom2=1)]
    contact = reader.strict_success(trace[-1])
    clip = rollout._encode_video(frames, env)
    with av.open(BytesIO(clip)) as video:
        if sum(1 for _ in video.decode(video=0)) != len(frames):
            raise ValueError("Incomplete strict diagnostic recording")
    return dict(shard_id=shard_id, worker=worker, worker_source_sha256=source, success_trace=trace,
                strict_success=strict, contact_strict_success=contact, video_sha256=sha256(clip).hexdigest()), clip


def evidence(out, row, run_id, *, publish=False):
    """Publish once from the sealed worker return and recheck both copies on admission."""
    probe = row.get("strict_diagnostic")
    if (not isinstance(probe, dict) or probe.get("shard_id") != row["shard_id"] or probe.get("worker") != row["modal_worker"]
            or probe.get("worker_source_sha256") != row["worker_source_sha256"]
            or probe.get("strict_success") is not True or probe.get("contact_strict_success") is not False
            or probe.get("success_trace") != [True] * envs.SUCCESS_HOLD_STEPS
            or not all(value is True for value in probe["success_trace"])):
        raise ValueError("Missing or invalid strict diagnostic evidence")
    directory = out / DIRECTORY
    diagnostic = dict(probe, method=METHOD, arm=f"{METHOD}:0", task_id=-1, start=-1, video=VIDEO,
                      success=probe["success_trace"][-1], voided=False)
    args = (directory, [diagnostic], {(-1, -1)}, run_id, p.manifest_sha256(diagnostic), 1, stage_audit.DEFAULT_SEED)
    if publish:
        stage_audit.publish_audit_videos(*args, methods=(METHOD,))
    report = stage_audit.audit_report(*args, methods=(METHOD,))
    if report["selected_per_method"] != {METHOD: 1}:
        raise ValueError("Strict diagnostic requires a published audit clip")
    return dict(probe, selection_sha256=report["selection_sha256"])
