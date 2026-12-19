import numpy as np
import pytest

from pose_rep_counter.stabilizer import LandmarkStabilizer


def frame(x, visibility=1.0):
    return np.array([[x, x, 0.0, visibility], [0.5, 0.5, 0.0, 1.0]])


def test_smoothing_reduces_jitter():
    noise = np.random.default_rng(1).normal(0.5, 0.02, 300)
    stabilizer = LandmarkStabilizer(alpha=0.3)
    smooth = [stabilizer.update(frame(x))[0, 0] for x in noise]
    assert np.std(np.diff(smooth)) < 0.4 * np.std(np.diff(noise))


def test_hidden_landmark_is_held_then_dropped():
    stabilizer = LandmarkStabilizer(max_hold=2)
    stabilizer.update(frame(0.3))
    for _ in range(2):
        held = stabilizer.update(frame(0.9, visibility=0.1))
        assert held[0, 0] == pytest.approx(0.3) and held[0, 3] == 1
    assert stabilizer.update(frame(0.9, visibility=0.1))[0, 3] == 0


def test_returning_landmark_does_not_slide_from_the_old_position():
    stabilizer = LandmarkStabilizer(max_hold=1)
    stabilizer.update(frame(0.1))
    for _ in range(3):
        stabilizer.update(frame(0.1, visibility=0))
    assert stabilizer.update(frame(0.9))[0, 0] == pytest.approx(0.9)


def test_person_leaves_and_everything_resets():
    stabilizer = LandmarkStabilizer(max_hold=2)
    assert stabilizer.update(None) is None
    stabilizer.update(frame(0.3))
    assert stabilizer.update(None) is not None
    assert [stabilizer.update(None) for _ in range(3)][-1] is None


def test_input_is_not_modified():
    stabilizer, first = LandmarkStabilizer(), frame(0.2)
    stabilizer.update(first)
    stabilizer.update(frame(0.8))
    assert np.array_equal(first, frame(0.2))


def test_bad_alpha():
    with pytest.raises(ValueError):
        LandmarkStabilizer(alpha=0)
