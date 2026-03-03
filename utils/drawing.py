import cv2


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


def draw_hud(frame, frame_count: int, shake_hits: int, now_sec: float, last_shake_ts: float):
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
    cv2.putText(
        frame,
        "Target hand: Right",
        (15, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
