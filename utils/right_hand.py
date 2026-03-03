from dataclasses import dataclass
from typing import Optional


@dataclass
class HandCandidate:
    idx: int
    wrist_x: float
    wrist_y: float
    score: float


class RightHandSelector:
    def __init__(self, match_dist: float):
        self.match_dist = match_dist
        self.prev_wrist: Optional[tuple[float, float]] = None

    @staticmethod
    def _score_hand(hand_lms) -> float:
        wrist = hand_lms[0]
        xs = [lm.x for lm in hand_lms]
        ys = [lm.y for lm in hand_lms]
        area = max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
        center_bonus = max(0.0, 1.0 - abs(wrist.x - 0.5) * 2.0)
        return 0.55 * wrist.y + 0.30 * center_bonus + 0.15 * area

    @staticmethod
    def _is_right_hand(handedness_entry) -> bool:
        if not handedness_entry:
            return False
        cat = handedness_entry[0]
        name = (cat.category_name or cat.display_name or "").strip().lower()
        return name == "right"

    def select(self, hand_landmarks_list, handedness_list) -> Optional[int]:
        if not hand_landmarks_list:
            self.prev_wrist = None
            return None

        candidates: list[HandCandidate] = []
        for i, hand_lms in enumerate(hand_landmarks_list):
            if not handedness_list or i >= len(handedness_list) or not self._is_right_hand(handedness_list[i]):
                continue
            wrist = hand_lms[0]
            candidates.append(
                HandCandidate(
                    idx=i,
                    wrist_x=wrist.x,
                    wrist_y=wrist.y,
                    score=self._score_hand(hand_lms),
                )
            )

        if not candidates:
            self.prev_wrist = None
            return None

        selected: Optional[HandCandidate] = None
        if self.prev_wrist is not None:
            best_dist = 1e9
            for c in candidates:
                dx = c.wrist_x - self.prev_wrist[0]
                dy = c.wrist_y - self.prev_wrist[1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    selected = c
            if best_dist > self.match_dist:
                selected = None

        if selected is None:
            selected = max(candidates, key=lambda c: c.score)

        self.prev_wrist = (selected.wrist_x, selected.wrist_y)
        return selected.idx
