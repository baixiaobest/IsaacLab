from collections import deque
from dataclasses import dataclass


@dataclass
class Schedule:
    stride_initial: float = 0.10
    stride_max: float = 0.20
    stride_increment: float = 0.02
    speed_initial: float = 0.125
    speed_max: float = 1.0
    tolerance_initial: float = 0.07
    tolerance_final: float = 0.05
    tolerance_decrement: float = 0.01
    window_size: int = 100
    min_completions_per_leg: int = 5
    promotion_ratio: float = 0.8
    level: int = 0
    frozen: bool = False
    fixed_evaluation: bool = False


class Curriculum:
    def __init__(self, cfg):
        self.cfg = cfg
        self.level = cfg.level
        self.window = deque(maxlen=cfg.window_size)
        self.distance_steps = round((cfg.stride_max - cfg.stride_initial) / cfg.stride_increment)
        self.last = self.distance_steps + round(
            (cfg.tolerance_initial - cfg.tolerance_final) / cfg.tolerance_decrement
        )
        if not 0 <= self.level <= self.last:
            raise ValueError("Invalid curriculum level")

    def parameters(self):
        c = self.cfg
        stride = min(c.stride_max, c.stride_initial + self.level * c.stride_increment)
        tolerance = max(
            c.tolerance_final, c.tolerance_initial - max(0, self.level - self.distance_steps) * c.tolerance_decrement
        )
        progress = min(self.level / self.distance_steps, 1.0) if self.distance_steps else 1.0
        speed = c.speed_initial + progress * (c.speed_max - c.speed_initial)
        return stride, speed, 0.05 if c.fixed_evaluation else tolerance

    def update(self, minimum):
        c = self.cfg
        if c.frozen or self.level == self.last:
            return
        for n in minimum:
            self.window.append(n >= c.min_completions_per_leg)
            if len(self.window) == c.window_size and sum(self.window) >= c.promotion_ratio * c.window_size:
                self.level += 1
                self.window.clear()
                break
