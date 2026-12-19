# Pose rep counter

Tracks the body in real time, measures joint angles and counts exercise repetitions from a webcam or video.

## How it works

1. **MediaPipe Pose Landmarker** finds 33 body landmarks.
2. A **stabiliser** smooths jitter and holds a hidden joint for a few frames. If the joint stays hidden, it is
   ignored, so the app never trusts an old position for long.
3. The **joint angle** is measured on the side of the body the camera sees best.
4. A **state machine** counts a repetition only after a full movement: from the start position, past the
   target angle, and back. Half reps and jitter are not counted. The furthest angle of each rep is saved.

| Exercise | Joint | Start | Target |
|---|---|---|---|
| `squat` | knee | 160° | 100° |
| `curl` | elbow | 150° | 50° |
| `arm-raise` | shoulder | 30° | 85° |

To add an exercise, add one line to `EXERCISES` in `pose_rep_counter/exercises.py`.

## Run it

```
pip install -r requirements.txt
python -m pose_rep_counter --exercise squat
python -m pose_rep_counter --exercise curl --input video.mp4 --output result.mp4
```

The pose model (about 6 MB) downloads on the first run.

## Limits

- Angles are measured in the 2D image, so stand side-on for squats and curls, and face the camera for arm raises.
- The whole limb must be visible. The model can miss people who are cut off at the waist.
- The target angles are general values, not medical advice.
- Counting is tested on simulated movements. It has not been measured on labelled exercise videos yet.

## Tests

`python -m pytest` needs no camera or model.

---

More of my work: [rania334.github.io/portfolio](https://rania334.github.io/portfolio/)
