import time

import cv2
import mediapipe as mp

from utils.drawing import draw_hud, draw_tasks_landmarks
from utils.io import find_model_path
from utils.right_hand import RightHandSelector
from utils.shake import ShakeDetector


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
    right_selector = RightHandSelector(match_dist=args.ego_match_dist)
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
            '''print('-------------hand_landmarks-------------------')
            print(result.hand_landmarks)
            print(len(result.hand_landmarks[0]))
            print('-------------handedness-------------------')
            print(result.handedness)
            print(len(result.handedness))
            print('---------------------------------------------')
            print(result)
            exit()'''

            if result.hand_landmarks:
                selected_idx = right_selector.select(result.hand_landmarks, result.handedness)
                if selected_idx is not None:
                    i = selected_idx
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
                right_selector.select([], None)

            if shake_detector.update(primary_wrist_x, now_sec):
                shake_hits += 1
                last_shake_ts = now_sec

            frame_count += 1
            draw_hud(frame, frame_count, shake_hits, now_sec, last_shake_ts)
            writer.write(frame)

    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    print(f"FPS: {frame_count / (end_time - start_time)}")
