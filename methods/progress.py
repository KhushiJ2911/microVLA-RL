"""The fixed Stage 1 potential and the episode geometry it reads."""
from hashlib import sha256
from pathlib import Path

import numpy as np


GOAL_BOWL = "akita_black_bowl_1"
GOAL_PLATE = "plate_1"
MAX_PHI = .7
# The stored bowl_pad_contacts field uses [left, right] whole-finger contact flags.
FIELDS = dict(eef_position=(3,), bowl_pose=(7,), plate_pose=(7,),
              bowl_pad_contacts=(2,), initial_bowl_plate_z=(2,))


def version_sha256():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def validate_inputs(data, decisions):
    for field, shape in FIELDS.items():
        values = data[field] if field in data else None
        kinds = "b" if field == "bowl_pad_contacts" else "f"
        if (values is None or values.shape != (decisions, *shape) or values.dtype.kind not in kinds
                or not np.isfinite(values).all()):
            raise ValueError(f"Invalid progress field {field}")
    initial = data["initial_bowl_plate_z"]
    first = [data["bowl_pose"][0, 2], data["plate_pose"][0, 2]]
    if not np.all(initial == first):
        raise ValueError("Progress heights must match the settled start on every decision")


def z_target(initial_bowl_plate_z):
    return np.max(initial_bowl_plate_z, axis=-1) + .10


def potential(eef_position, bowl_pose, plate_pose, bowl_pad_contacts, initial_bowl_plate_z):
    bowl = bowl_pose[..., :3]
    reach = .1 * (1 - np.tanh(10 * np.linalg.norm(eef_position - bowl, axis=-1)))
    grasped = np.all(bowl_pad_contacts, axis=-1)
    target = z_target(initial_bowl_plate_z)
    lift = .35 + .15 * (1 - np.tanh(15 * np.maximum(0, target - bowl[..., 2])))
    distance = np.linalg.norm(bowl[..., :2] - plate_pose[..., :2], axis=-1)
    hover = .5 + .2 * (1 - np.tanh(10 * distance))
    hovering = (bowl[..., 2] >= target - .02) | (distance <= .03)
    return np.where(grasped, np.maximum(lift, np.where(hovering, hover, 0.)), reach)


def from_recording(data):
    return potential(*(data[field] for field in FIELDS))


def finger_contacts(pairs, bowl_geoms, finger_geoms):
    touching = set()
    for first, second in pairs:
        if first in bowl_geoms:
            touching.add(second)
        if second in bowl_geoms:
            touching.add(first)
    return np.array([bool(touching & finger) for finger in finger_geoms])


def strict_success(on_plate, contacts, upright_cosine, velocity, plate_position, initial_plate_position):
    return bool(on_plate and not np.any(contacts) and upright_cosine > np.cos(np.deg2rad(15))
                and np.linalg.norm(velocity) < .01
                and np.linalg.norm(plate_position - initial_plate_position) < .02)


class LiberoProgress:
    """Read world-frame positions, wxyz quaternions, and collision pairs from one settled sim."""

    def __init__(self, domain):
        self.sim = sim = domain.sim
        self.bowl, self.plate = (domain.obj_body_id[name] for name in (GOAL_BOWL, GOAL_PLATE))
        self.bowl_geoms = {sim.model.geom_name2id(name) for name in domain.objects_dict[GOAL_BOWL].contact_geoms}
        robot, = domain.robots
        self.eef = robot.eef_site_id
        groups = robot.gripper.important_geoms
        self.finger_geoms = tuple({sim.model.geom_name2id(name) for name in groups[side]}
                                  for side in ("left_finger", "right_finger"))
        if any(not ids or -1 in ids for ids in (self.bowl_geoms, *self.finger_geoms)):
            raise ValueError("LIBERO goal bowl or Panda finger collision geoms are missing")
        self.initial_plate = sim.data.body_xpos[self.plate].copy()
        self.initial_z = sim.data.body_xpos[[self.bowl, self.plate], 2].copy()

    def contacts(self):
        data = self.sim.data
        return finger_contacts(((data.contact[i].geom1, data.contact[i].geom2) for i in range(data.ncon)),
                               self.bowl_geoms, self.finger_geoms)

    def snapshot(self):
        data = self.sim.data
        return dict(eef_position=data.site_xpos[self.eef].copy(),
                    bowl_pose=np.concatenate((data.body_xpos[self.bowl], data.body_xquat[self.bowl])),
                    plate_pose=np.concatenate((data.body_xpos[self.plate], data.body_xquat[self.plate])),
                    bowl_pad_contacts=self.contacts(), initial_bowl_plate_z=self.initial_z.copy())

    def strict_success(self, on_plate):
        data = self.sim.data
        bowl_name = self.sim.model.body_id2name(self.bowl)
        return strict_success(on_plate, self.contacts(), data.body_xmat[self.bowl].reshape(3, 3)[2, 2],
                              data.get_body_xvelp(bowl_name), data.body_xpos[self.plate], self.initial_plate)
