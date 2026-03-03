from typing import Optional


class ShakeDetector:
    def __init__(
        self,
        min_amp: float,
        min_vel: float,
        required_changes: int,
        max_gap_s: float,
        cooldown_s: float,
    ):
        self.min_amp = min_amp # Amplitude
        self.min_vel = min_vel # Velocity
        self.required_changes = required_changes
        self.max_gap_s = max_gap_s # Max gap seconds
        self.cooldown_s = cooldown_s # Cooldown seconds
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
