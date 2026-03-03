#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import time

import cv2
import mediapipe as mp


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
        "--ego-hands",
        type=int,
        default=1,
        choices=[1, 2],
        help="How many first-person hands to keep (1 or 2).",
    )
    parser.add_argument(
        "--ego-match-dist",
        type=float,
        default=0.25,
        help="Max normalized wrist distance for temporal hand matching.",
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


def build_writer(cap: cv2.VideoCapture, output_path: Path) -> tuple[cv2.VideoWriter, float]:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240:
        fps = 30.0

    for fourcc_name in ("H264", "X264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, fps
    raise RuntimeError("No suitable video codec found (tried avc1, H264, X264, mp4v)")


def find_model_path(explicit_model: Optional[str]) -> Optional[Path]:
    if explicit_model:
        p = Path(explicit_model).expanduser().resolve()
        return p if p.exists() else None

    candidates = [
        Path("hand_landmarker.task"),
        Path("models/hand_landmarker.task"),
        Path("/Users/leowang/Code/gesture/hand_landmarker.task"),
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def draw_tasks_landmarks(
    frame,
    hand_landmarks,
    connections,
    draw_index: bool,
    line_color=(0, 255, 255),
    point_color=(50, 210, 50),
):
    h, w, _ = frame.shape

    for conn in connections:
        s = hand_landmarks[conn.start]
        e = hand_landmarks[conn.end]
        x1, y1 = int(s.x * w), int(s.y * h)
        x2, y2 = int(e.x * w), int(e.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), line_color, 2, cv2.LINE_AA)

    for idx, lm in enumerate(hand_landmarks):
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 3, point_color, -1, cv2.LINE_AA)
        if draw_index:
            cv2.putText(
                frame,
                str(idx),
                (x + 2, y - 2),
                cv2.FONT_HERSHEY_PLAIN,
                0.8,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


@dataclass
class HandCandidate:
    idx: int
    wrist_x: float
    wrist_y: float
    score: float


class EgoHandSelector:
    def __init__(self, ego_hands: int, match_dist: float):
        self.ego_hands = ego_hands
        self.match_dist = match_dist
        self.prev_wrists: list[Optional[tuple[float, float]]] = [None] * ego_hands

    @staticmethod
    def _score_hand(hand_lms) -> float:
        wrist = hand_lms[0]
        xs = [lm.x for lm in hand_lms]
        ys = [lm.y for lm in hand_lms]
        area = max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
        center_bonus = max(0.0, 1.0 - abs(wrist.x - 0.5) * 2.0)
        # First-person prior: near bottom + near center + larger projected area.
        return 0.55 * wrist.y + 0.30 * center_bonus + 0.15 * area

    def select(self, hand_landmarks_list) -> list[int]:
        if not hand_landmarks_list:
            self.prev_wrists = [None] * self.ego_hands
            return []

        candidates: list[HandCandidate] = []
        for i, hand_lms in enumerate(hand_landmarks_list):
            wrist = hand_lms[0]
            candidates.append(
                HandCandidate(
                    idx=i,
                    wrist_x=wrist.x,
                    wrist_y=wrist.y,
                    score=self._score_hand(hand_lms),
                )
            )

        available = {c.idx for c in candidates}
        selected_slots: list[Optional[int]] = [None] * self.ego_hands

        for slot in range(self.ego_hands):
            prev = self.prev_wrists[slot]
            if prev is None:
                continue
            best_idx = None
            best_dist = 1e9
            for c in candidates:
                if c.idx not in available:
                    continue
                dx = c.wrist_x - prev[0]
                dy = c.wrist_y - prev[1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = c.idx
            if best_idx is not None and best_dist <= self.match_dist:
                selected_slots[slot] = best_idx
                available.remove(best_idx)

        for slot in range(self.ego_hands):
            if selected_slots[slot] is not None:
                continue
            best = None
            for c in candidates:
                if c.idx not in available:
                    continue
                if best is None or c.score > best.score:
                    best = c
            if best is not None:
                selected_slots[slot] = best.idx
                available.remove(best.idx)

        selected = [idx for idx in selected_slots if idx is not None]
        for slot in range(self.ego_hands):
            idx = selected_slots[slot]
            if idx is None:
                self.prev_wrists[slot] = None
                continue
            wrist = hand_landmarks_list[idx][0]
            self.prev_wrists[slot] = (wrist.x, wrist.y)
        return selected


class ShakeDetector:
    def __init__(
        self,
        min_amp: float,
        min_vel: float,
        required_changes: int,
        max_gap_s: float,
        cooldown_s: float,
    ):
        self.min_amp = min_amp
        self.min_vel = min_vel
        self.required_changes = required_changes
        self.max_gap_s = max_gap_s
        self.cooldown_s = cooldown_s
        self.reset()

    def reset(self):
        self.last_x = None
        self.last_t = None
        self.last_sign = 0
        self.last_extreme_x = None
        self.last_change_t = None
        self.change_count = 0
        self.trigger_time = -1e9

    def update(self, x: Optional[float], t: float) -> bool:
        if x is None:
            return False

        if self.last_t is not None and t - self.last_t > self.max_gap_s:
            self.last_x = x
            self.last_t = t
            self.last_sign = 0
            self.last_extreme_x = x
            self.last_change_t = None
            self.change_count = 0
            return False

        if self.last_x is None:
            self.last_x = x
            self.last_t = t
            self.last_extreme_x = x
            return False

        dt = max(1e-6, t - self.last_t)
        dx = x - self.last_x
        vel = dx / dt

        sign = 0
        if abs(vel) >= self.min_vel:
            sign = 1 if vel > 0 else -1

        triggered = False
        if sign != 0 and self.last_sign != 0 and sign != self.last_sign:
            amp = abs(x - (self.last_extreme_x if self.last_extreme_x is not None else self.last_x))
            if amp >= self.min_amp:
                if self.last_change_t is not None and t - self.last_change_t > self.max_gap_s:
                    self.change_count = 0
                self.change_count += 1
                self.last_change_t = t
                self.last_extreme_x = x

                if self.change_count >= self.required_changes and t - self.trigger_time >= self.cooldown_s:
                    triggered = True
                    self.trigger_time = t
                    self.change_count = 0
            else:
                self.last_extreme_x = x

        if sign != 0:
            self.last_sign = sign
        self.last_x = x
        self.last_t = t
        return triggered


def run_with_tasks(args, cap: cv2.VideoCapture, writer: cv2.VideoWriter, fps: float) -> None:
    model_path = find_model_path(args.model)
    if model_path is None:
        raise FileNotFoundError(
            "MediaPipe Tasks API requires a hand landmarker model (.task). "
            "Please provide --model /path/to/hand_landmarker.task"
        )

    BaseOptions = mp.tasks.BaseOptions
    Vision = mp.tasks.vision

    options = Vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(model_path),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=Vision.RunningMode.VIDEO,
        num_hands=args.max_hands,
        min_hand_detection_confidence=args.det_conf,
        min_hand_presence_confidence=args.presence_conf,
        min_tracking_confidence=args.track_conf,
    )

    frame_count = 0
    start_time = time.time()
    ego_selector = EgoHandSelector(ego_hands=args.ego_hands, match_dist=args.ego_match_dist)
    shake_detector = ShakeDetector(
        min_amp=args.shake_min_amp,
        min_vel=args.shake_min_vel,
        required_changes=args.shake_changes,
        max_gap_s=args.shake_max_gap,
        cooldown_s=args.shake_cooldown,
    )
    shake_hits = 0
    last_shake_ts = -1e9
    with Vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_count * 1000.0 / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            now_sec = timestamp_ms / 1000.0
            primary_wrist_x = None

            if result.hand_landmarks:
                selected_idxs = ego_selector.select(result.hand_landmarks)
                for draw_rank, i in enumerate(selected_idxs):
                    hand_lms = result.hand_landmarks[i]
                    draw_tasks_landmarks(
                        frame,
                        hand_lms,
                        Vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        args.draw_index,
                    )

                    label = "Hand"
                    score = None
                    if result.handedness and i < len(result.handedness) and result.handedness[i]:
                        cat = result.handedness[i][0]
                        label = cat.category_name or cat.display_name or "Hand"
                        score = cat.score
                    if draw_rank == 0:
                        label = f"Ego-{label}"
                        primary_wrist_x = hand_lms[0].x

                    wrist = hand_lms[0]
                    h, w, _ = frame.shape
                    x = min(max(int(wrist.x * w), 0), w - 1)
                    y = min(max(int(wrist.y * h) - 10, 20), h - 1)
                    text = label if score is None else f"{label} {score:.2f}"
                    cv2.putText(
                        frame,
                        text,
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (30, 220, 255),
                        2,
                        cv2.LINE_AA,
                    )
            else:
                ego_selector.select([])

            if shake_detector.update(primary_wrist_x, now_sec):
                shake_hits += 1
                last_shake_ts = now_sec

            frame_count += 1
            cv2.putText(
                frame,
                f"Frame: {frame_count}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 120),
                2,
                cv2.LINE_AA,
            )
            status_color = (0, 230, 255) if (now_sec - last_shake_ts) < 0.8 else (180, 180, 180)
            cv2.putText(
                frame,
                f"Shake x2 count: {shake_hits}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Action: SHAKE_X2" if (now_sec - last_shake_ts) < 0.8 else "Action: -",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                status_color,
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    print(f"FPS: {frame_count / (end_time - start_time)}")
    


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
            raise RuntimeError(
                "Unsupported mediapipe package layout: no tasks.vision.HandLandmarker"
            )
    finally:
        cap.release()
        writer.release()

    print(f"Done. Output saved to: {output_path}")


if __name__ == "__main__":
    main()
