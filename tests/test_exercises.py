import numpy as np
import pytest

from pose_rep_counter.exercises import EXERCISES, RepCounter, angle, joint_angle


def wave(low, high, reps, steps=20):
    """Angle that starts high, dips to low and returns, `reps` times."""
    t = np.linspace(0, 2 * np.pi * reps, steps * reps + 1)
    return high - (high - low) * (1 - np.cos(t)) / 2


def count(exercise, values):
    counter = RepCounter(EXERCISES[exercise])
    for v in values:
        counter.update(v)
    return counter


@pytest.mark.parametrize("c, expected", [((1, 0), 90), ((0, -1), 180), ((0, 1), 0)])
def test_angle(c, expected):
    assert angle((0, 1), (0, 0), c) == pytest.approx(expected)


def test_angle_with_identical_points_is_nan():
    assert np.isnan(angle((0, 0), (0, 0), (1, 1)))


def test_counts_full_squats_and_records_depth():
    counter = count("squat", wave(80, 175, reps=5))
    assert counter.count == 5
    assert counter.depths == pytest.approx([80] * 5, abs=2)


def test_half_squats_do_not_count():
    assert count("squat", wave(120, 175, reps=5)).count == 0


def test_opening_exercise():
    assert count("arm-raise", 180 - wave(90, 165, reps=3)).count == 3


def test_jitter_at_the_bottom_does_not_add_reps():
    noise = np.random.default_rng(0).normal(0, 8, 200)
    assert count("squat", [170, *(100 + noise), 170]).count == 1


def test_starting_in_the_middle_of_a_rep_does_not_count():
    assert count("squat", [90, 120, 170]).count == 0


def test_missing_angles_are_skipped():
    assert count("squat", [170, None, 90, None, None, 170]).count == 1


def test_angle_uses_real_aspect_ratio_and_the_visible_side():
    landmarks = np.zeros((33, 4))
    for index, point in zip((24, 26, 28), [(0.5, 0.2), (0.5, 0.5), (0.6, 0.5)]):
        landmarks[index] = (*point, 0, 0.9)
    landmarks[26, :2] = (0.5, 0.5)
    landmarks[24, :2] = (0.6, 0.3)  # 200 px right, 200 px up in a 2000 x 1000 frame
    assert joint_angle(landmarks, (2000, 1000), EXERCISES["squat"]) == pytest.approx(45)
    landmarks[:, 3] = 0.1
    assert joint_angle(landmarks, (2000, 1000), EXERCISES["squat"]) is None
