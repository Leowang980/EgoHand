from pathlib import Path

import cv2
import mediapipe as mp
from utils.io import build_writer
from utils.tasks_runner import run_with_tasks
import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize first-person hand keypoints from video with MediaPipe."
    )
    parser.add_argument("input", type=str, help="Input video path.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output video path. Defaults to <input_stem>_hands.mp4",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to hand_landmarker.task (required for MediaPipe Tasks API).",
    )
    parser.add_argument("--draw-index", action="store_true", help="Draw landmark index labels (0-20).")
    parser.add_argument("--max-hands", type=int, default=2, help="Maximum number of hands.")
    parser.add_argument(
        "--ego-match-dist",
        type=float,
        default=0.25,
        help="Max normalized wrist distance for right-hand temporal matching.",
    )
    parser.add_argument("--det-conf", type=float, default=0.5, help="Detection confidence.")
    parser.add_argument("--presence-conf", type=float, default=0.5, help="Hand presence confidence.")
    parser.add_argument("--track-conf", type=float, default=0.5, help="Tracking confidence.")
    parser.add_argument(
        "--shake-changes",
        type=int,
        default=4,
        help="Direction-change count for shake action, 4 ~= back-and-forth twice.",
    )
    parser.add_argument("--shake-min-amp", type=float, default=0.035, help="Min normalized swing amplitude.")
    parser.add_argument("--shake-min-vel", type=float, default=0.004, help="Min normalized x-velocity.")
    parser.add_argument("--shake-max-gap", type=float, default=0.9, help="Max seconds between valid swings.")
    parser.add_argument("--shake-cooldown", type=float, default=1.2, help="Cooldown seconds after trigger.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_hands.mp4")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_path}")

    writer, fps = build_writer(cap, output_path)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create output video: {output_path}")

    try:
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and hasattr(mp.tasks.vision, "HandLandmarker"):
            run_with_tasks(args, cap, writer, fps)
        else:
            raise RuntimeError("Unsupported mediapipe package layout: no tasks.vision.HandLandmarker")
    finally:
        cap.release()
        writer.release()

    print(f"Done. Output saved to: {output_path}")


if __name__ == "__main__":
    main()
