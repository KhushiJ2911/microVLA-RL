import numpy as np
import pytest

from methods import progress


def pose(x, y, z):
    return np.array([x, y, z, 1., 0., 0., 0.])


def phi(bowl, contacts, *, eef=None, initial=(.90, .90)):
    bowl = np.asarray(bowl)
    return progress.potential(bowl[..., :3] if eef is None else eef, bowl, pose(0, 0, .9),
                              np.asarray(contacts), np.asarray(initial))


def test_pick_place_potential_increases_through_grasp_lift_and_hover_then_falls_on_release():
    bowl = [pose(.2, 0, .9), pose(.2, 0, .9), pose(.2, 0, .95), pose(.2, 0, 1.),
            pose(.08, 0, 1.), pose(.0, 0, 1.), pose(.0, 0, .92)]
    eef = np.array(bowl)[:, :3].copy()
    eef[0, 0] += .18
    values = phi(bowl, [[0, 0], *([[1, 1]] * 6)], eef=eef)
    assert np.all(np.diff(values[:-1]) > 0)
    assert values[0] == pytest.approx(.1 * (1 - np.tanh(1.8)))
    assert values[1] == pytest.approx(.35 + .15 * (1 - np.tanh(1.5)))
    assert values[-1] == values[-2] == pytest.approx(.7)
    assert phi(bowl[-1], [0, 0]) == pytest.approx(.1)


@pytest.mark.parametrize("pairs, flags", [
    ([(1, 30), (30, 2)], [False, False]),  # Distractor bowl.
    ([(1, 40), (2, 40), (40, 10)], [False, False]),  # Drawer wall also touches the goal bowl.
    ([(10, 1), (2, 30)], [True, False]),  # Right finger is touching the distractor.
    ([(10, 1), (4, 11)], [True, True]),  # Left pad and right finger body.
    ([(10, 3)], [True, False]),  # Left finger body only.
    ([], [False, False]),
], ids=["wrong-bowl", "drawer-wall", "one-finger-on-goal", "pad-and-finger-body", "one-finger-body", "released"])
def test_grasp_and_release_use_whole_finger_collision_pairs_with_named_goal_bowl(pairs, flags):
    # IDs 1 and 2 are pads. IDs 3 and 4 are finger bodies.
    contacts = progress.finger_contacts(pairs, {10, 11}, ({1, 3}, {2, 4}))
    assert contacts.tolist() == flags
    assert phi(pose(0., 0., 1.), contacts) == pytest.approx(.7 if all(flags) else .1)
    plate_position = np.zeros(3)
    released = progress.strict_success(True, contacts, 1., np.zeros(3), plate_position, plate_position)
    assert released == (not any(flags))


def test_drawer_target_clears_raised_start_and_plate():
    # The drawer's bowl starts above the goal plate and must clear its lip.
    assert progress.z_target([1.01, .91]) == pytest.approx(1.11)
    assert progress.z_target([.91, 1.02]) == pytest.approx(1.12)
    assert phi(pose(.10, 0, 1.01), [1, 1], initial=(1.01, .91)) < .5


def test_lowering_inside_tolerance_keeps_hover_without_a_latch():
    expected = .5 + .2 * (1 - np.tanh(.3))
    assert phi(pose(.03, 0, .91), [1, 1]) == pytest.approx(expected)
    assert phi(pose(.03, 0, 1.05), [1, 1]) == pytest.approx(expected)
    assert phi(pose(.031, 0, .91), [1, 1]) < .5
    assert phi(pose(.031, 0, .98), [1, 1]) > .5
    assert phi(pose(.031, 0, .979), [1, 1]) < .5


def test_phi_bound_over_positions_and_contacts():
    rng = np.random.default_rng(3)
    bowls = rng.normal(size=(512, 7))
    bowls[0, :3] = [0., 0., 1.]
    values = phi(bowls, np.ones((len(bowls), 2)))
    assert np.all((0 <= values) & (values <= .7))
    assert values.max() == .7


@pytest.mark.parametrize("change", [
    {"on_plate": False}, {"contacts": [True, False]}, {"contacts": [False, True]},
    {"upright_cosine": np.cos(np.deg2rad(15))}, {"velocity": [.01, 0., 0.]},
    {"plate_position": np.array([.02, 0., 0.])},
])
def test_strict_success_requires_release_upright_rest_stationary_plate_and_on(change):
    state = dict(on_plate=True, contacts=[False, False], upright_cosine=1., velocity=[0., 0., 0.],
                 plate_position=np.array([0., 0., .019]), initial_plate_position=np.zeros(3))
    assert progress.strict_success(**state)
    assert not progress.strict_success(**(state | change))


@pytest.mark.parametrize("field", progress.FIELDS)
def test_progress_recording_requires_every_geometry_field(field):
    valid = {name: np.zeros((2, *shape), dtype=bool if name == "bowl_pad_contacts" else float)
             for name, shape in progress.FIELDS.items()}
    progress.validate_inputs(valid, 2)
    del valid[field]
    with pytest.raises(ValueError, match=field):
        progress.validate_inputs(valid, 2)


def test_progress_recording_pins_both_settled_heights_even_after_objects_move():
    values = {name: np.zeros((2, *shape), dtype=bool if name == "bowl_pad_contacts" else float)
              for name, shape in progress.FIELDS.items()}
    values["bowl_pose"][:, 2] = [.9, 1.]
    values["plate_pose"][:, 2] = [.92, .96]
    values["initial_bowl_plate_z"][:] = [.9, .92]
    progress.validate_inputs(values, 2)
    values["initial_bowl_plate_z"][1, 0] = 1.
    with pytest.raises(ValueError, match="settled start"):
        progress.validate_inputs(values, 2)
