"""Inspect grasp detection on every stored state of four LIBERO-Spatial demos."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from core.common import atomic_write, microvla_root
from infra.modal_app import image_for, modal
from infra.modal_progress import (CONFIG, HF_DATASET, HF_REVISION, MANIFEST, REMOTE_MANIFEST,
                                  demo_manifest, demo_model, download_demo, verified_demo)
from infra.spend import MARGIN, reserve
from methods import progress


APP_NAME = "microvla-phi-diagnostic"
TIMEOUT = 15 * 60
TASKS = (2, 6)
DEMOS = ("demo_0", "demo_1")


def evaluate_potential(recording):
    """Capture the registered potential's intermediate values at return."""
    values = {}
    code = progress.potential.__code__

    def trace(frame, event, _arg):
        if frame.f_code is code:
            frame.f_trace_lines = False
            if event == "return":
                values.update(frame.f_locals)
            return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        phi = progress.from_recording(recording)
    finally:
        sys.settrace(previous)
    return phi, values


def potential_row(recording):
    phi, values = evaluate_potential(recording)
    bowl_xyz = recording["bowl_pose"][:3]
    # Force one side of the hover OR false at a time to read the other predicate.
    distant_plate = recording["plate_pose"].copy()
    distant_plate[0] = float("inf")
    low_bowl = recording["bowl_pose"].copy()
    low_bowl[2] = -float("inf")
    _, height_only = evaluate_potential(recording | {"plate_pose": distant_plate})
    _, xy_only = evaluate_potential(recording | {"bowl_pose": low_bowl})
    return dict(phi=float(phi), reach=float(values["reach"]), lift=float(values["lift"]),
                hover=float(values["hover"]), grasped=bool(values["grasped"]),
                hovering=bool(values["hovering"]), hover_height_gate=bool(height_only["hovering"]),
                hover_xy_gate=bool(xy_only["hovering"]),
                left_finger_contact=bool(recording["bowl_pad_contacts"][0]),
                right_finger_contact=bool(recording["bowl_pad_contacts"][1]),
                bowl_minus_eef_xyz=(bowl_xyz - recording["eef_position"]).tolist(),
                bowl_z=float(bowl_xyz[2]), z_target=float(values["target"]),
                bowl_z_minus_target=float(bowl_xyz[2] - values["target"]),
                d_xy=float(values["distance"]))


def subtree_geoms(model, roots):
    bodies = set(roots)
    # MuJoCo body IDs are in tree order, with each parent preceding its children.
    for body in range(1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return {geom for geom, body in enumerate(model.geom_bodyid) if body in bodies}


def contact_geometry(reader, gripper, bowl_body_name):
    model = reader.sim.model
    finger_bodies = {model.jnt_bodyid[model.joint_name2id(joint)] for joint in gripper.joints}
    fingers = subtree_geoms(model, finger_bodies)
    left_finger, right_finger = reader.finger_geoms
    gripper_geoms = {
        geom: dict(id=geom, name=model.geom_id2name(geom), finger=geom in fingers,
                   left_finger=geom in left_finger, right_finger=geom in right_finger)
        for geom in subtree_geoms(model, {model.body_name2id(gripper.root_body)})
    }
    bowl_geoms = {
        geom: dict(id=geom, name=model.geom_id2name(geom), configured=geom in reader.bowl_geoms)
        for geom in subtree_geoms(model, {model.body_name2id(bowl_body_name)})
    }
    return gripper_geoms, bowl_geoms


def bowl_contacts(data, gripper_geoms, bowl_geoms):
    contacts = []
    # Read the same contact buffer as the grasp test and record constraint activity separately.
    for index in range(data.ncon):
        contact = data.contact[index]
        gripper, bowl = contact.geom1, contact.geom2
        if gripper in bowl_geoms and bowl in gripper_geoms:
            gripper, bowl = bowl, gripper
        if gripper in gripper_geoms and bowl in bowl_geoms:
            contacts.append(dict(gripper_geom=gripper_geoms[gripper], bowl_geom=bowl_geoms[bowl],
                                 constraint_active=bool(contact.efc_address >= 0)))
    return contacts


def summarize(rows, gripper_geoms, bowl_geoms):
    missed_states = []
    pair_counts = Counter()
    raw_missed_count = 0
    raw_pair_counts = Counter()
    for row in rows:
        if row["grasped"]:
            continue
        pairs, raw_pairs = set(), set()
        for contact in row["contacts"]:
            gripper, bowl = contact["gripper_geom"], contact["bowl_geom"]
            pair = (gripper["id"], bowl["id"])
            # Match LiberoProgress.contacts: configured geoms from the full contact buffer.
            if bowl["configured"] and (gripper["left_finger"] or gripper["right_finger"]):
                pairs.add(pair)
            if gripper["finger"]:
                raw_pairs.add(pair)
        if pairs:
            missed_states.append(row["state"])
            pair_counts.update(pairs)
        raw_missed_count += bool(raw_pairs)
        raw_pair_counts.update(raw_pairs)

    def by_geom_pair(counts):
        return [dict(gripper_geom=gripper_geoms[gripper], bowl_geom=bowl_geoms[bowl], states=count)
                for (gripper, bowl), count in sorted(counts.items())]

    return dict(states=len(rows), finger_contact_without_grasp=len(missed_states),
                first_state=missed_states[0] if missed_states else None,
                last_state=missed_states[-1] if missed_states else None,
                by_geom_pair=by_geom_pair(pair_counts), raw_finger_contact_without_grasp=raw_missed_count,
                raw_by_geom_pair=by_geom_pair(raw_pair_counts))


def replay_demo(domain, demo, assets):
    domain.reset_from_xml_string(demo_model(demo.attrs["model_file"], assets))
    sim = domain.sim
    sim.reset()
    states = demo["states"]
    if len(states) == 0:
        raise ValueError(f"No stored states in {demo.name}")
    robot, = domain.robots
    gripper = robot.gripper
    bowl_name = domain.objects_dict[progress.GOAL_BOWL].root_body
    rows = []
    for index, state in enumerate(states):
        sim.set_state_from_flattened(state)
        sim.forward()
        if index == 0:
            # Match the demo audit's initial heights from the first restored state.
            reader = progress.LiberoProgress(domain)
            gripper_geoms, bowl_geoms = contact_geometry(reader, gripper, bowl_name)
        rows.append(dict(state=index, **potential_row(reader.snapshot()),
                         finger_qpos={joint: float(sim.data.get_joint_qpos(joint)) for joint in gripper.joints},
                         contacts=bowl_contacts(sim.data, gripper_geoms, bowl_geoms)))
    return dict(states=rows, summary=summarize(rows, gripper_geoms, bowl_geoms))


def diagnose():
    start = time.perf_counter()
    import h5py
    from libero.libero import get_libero_path
    from libero.libero.benchmark import get_benchmark_dict
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = get_benchmark_dict()["libero_spatial"]()
    assets, bddl = (Path(get_libero_path(name)) for name in ("assets", "bddl_files"))
    manifest = demo_manifest(REMOTE_MANIFEST)
    results, verified = [], {}
    for task_id in TASKS:
        task = suite.get_task(task_id)
        name = f"{task.name}_demo.hdf5"
        expected = manifest[name]
        with download_demo(name, expected["size"]) as source:
            verified[name] = verified_demo(source, expected)
            wrapper = ControlEnv(bddl_file_name=str(bddl / task.problem_folder / task.bddl_file),
                                 use_camera_obs=False, has_offscreen_renderer=False)
            try:
                with h5py.File(source, "r") as file:
                    for demo_name in DEMOS:
                        replay = replay_demo(wrapper.env, file["data"][demo_name], assets)
                        results.append(dict(task=task_id, demo=demo_name, source=name, **replay))
            finally:
                wrapper.close()
    dataset = dict(repo_id=HF_DATASET, revision=HF_REVISION, source="huggingface", files=verified)
    report = dict(progress_sha256=progress.version_sha256(), dataset=dataset, demos=results)
    return report, time.perf_counter() - start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--spend-cap", required=True, type=float, help="cumulative Modal compute cap in USD")
    args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    out = args.out.expanduser().resolve()
    stage_runs = Path("runs/stage1")
    repo = Path(__file__).resolve().parents[1]
    if out.is_relative_to(stage_runs.resolve()) or out.is_relative_to((repo / stage_runs).resolve()):
        parser.error("--out must be outside the Stage 1 run directory")

    image = (image_for(microvla_root(), None, CONFIG, extra_packages=("h5py==3.16.0",))
             .add_local_python_source("infra.modal_phi_diagnostic", "infra.modal_progress", "core.stage_preflight")
             .add_local_file(MANIFEST, str(REMOTE_MANIFEST)))
    app = modal.App(APP_NAME)
    worker = app.function(image=image, cpu=CONFIG.cpu, memory=CONFIG.memory, timeout=TIMEOUT,
                          env={"HF_HUB_DISABLE_XET": "1"}, serialized=True)(diagnose)
    rate = CONFIG.hourly_cost / 3600
    with reserve(args.spend_cap, TIMEOUT * rate * MARGIN, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app):
            report, seconds = worker.remote()
        with atomic_write(out, "w") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        receipt.succeeded(seconds * rate)
    for demo in report["demos"]:
        print(json.dumps(dict(task=demo["task"], demo=demo["demo"], **demo["summary"])))


if __name__ == "__main__":
    main()
