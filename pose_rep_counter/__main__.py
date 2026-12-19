"""Command line: python -m pose_rep_counter --exercise squat

Uses the webcam unless you pass --input video.mp4. Press Esc to stop.
"""
from __future__ import annotations

import argparse
import time

import cv2

from .exercises import EXERCISES, RepCounter, joint_angle
from .pose import PoseEstimator, draw_skeleton
from .stabilizer import LandmarkStabilizer


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="pose_rep_counter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exercise", choices=EXERCISES, default="squat")
    p.add_argument("--input", default="0", help="video file, or a camera number (default 0)")
    p.add_argument("--output", help="save the annotated video")
    p.add_argument("--model", choices=["lite", "full", "heavy"], default="lite")
    p.add_argument("--alpha", type=float, default=0.6, help="smoothing: 1 = none, lower = smoother")
    p.add_argument("--no-window", action="store_true", help="run without a preview window")
    return p.parse_args(argv)


def write_text(frame, lines: list[str]) -> None:
    scale = frame.shape[1] / 900
    for i, text in enumerate(lines):
        origin = (round(15 * scale), round((35 + 34 * i) * scale))
        for color, extra in (((0, 0, 0), 4), ((255, 255, 255), 0)):
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                        max(1, round(2 * scale)) + extra, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    is_camera = args.input.isdigit()
    capture = cv2.VideoCapture(int(args.input) if is_camera else args.input)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open input: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    estimator, stabilizer = PoseEstimator(args.model), LandmarkStabilizer(alpha=args.alpha)
    counter, writer = RepCounter(EXERCISES[args.exercise]), None
    start, index, last_ms, busy = time.perf_counter(), 0, -1, 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            now = (time.perf_counter() - start) * 1000 if is_camera else index * 1000 / fps
            last_ms = max(last_ms + 1, int(now))  # MediaPipe needs increasing timestamps
            begin = time.perf_counter()
            landmarks = stabilizer.update(estimator(frame, last_ms))
            busy += time.perf_counter() - begin
            index += 1

            value = None
            if landmarks is not None:
                value = joint_angle(landmarks, (frame.shape[1], frame.shape[0]), counter.exercise)
                draw_skeleton(frame, landmarks)
            counter.update(value)
            write_text(frame, [f"{args.exercise}: {counter.count} reps",
                               "angle: --" if value is None else f"angle: {value:.0f}"])

            if args.output:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                writer.write(frame)
            if not args.no_window:
                cv2.imshow("Pose rep counter", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        capture.release()
        estimator.close()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    print(f"{args.exercise}: {counter.count} reps")
    if counter.depths:
        print("Furthest angle of each rep:", ", ".join(f"{d:.0f}" for d in counter.depths))
    if index:
        print(f"Pose speed: {index / busy:.0f} frames per second over {index} frames")


if __name__ == "__main__":
    main()
