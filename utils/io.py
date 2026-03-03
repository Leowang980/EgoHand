from pathlib import Path
from typing import Optional

import cv2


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
