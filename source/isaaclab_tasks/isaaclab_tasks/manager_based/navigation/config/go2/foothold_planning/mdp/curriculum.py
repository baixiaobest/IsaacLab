from dataclasses import dataclass

import torch


@dataclass
class Schedule:
    stride_initial: float = 0.10
    stride_increment: float = 0.03
    stride_max: float = 0.25
    frequency_min: float = 1.5
    frequency_max_by_level: tuple[float, ...] = (3., 3., 3.5, 3.5, 4., 4., 4., 4.)
    tolerance_by_level: tuple[float, ...] = (0.07,) * 6 + (0.06, 0.05)
    promotion_hit_ratio: float = 0.70
    randomize_after_max_level: bool = True
    level: int = 0
    frozen: bool = False
    fixed_evaluation: bool = False


def required_hits(expected, ratio):
    return torch.ceil(expected * ratio).long()


def hit_targets(frequency, horizon_s, ratio):
    """Always use the full horizon, including for a fall or another early exit."""
    expected = frequency * horizon_s
    return expected, required_hits(expected, ratio)


class Curriculum:
    def __init__(self, cfg, n, device):
        self.cfg = cfg
        self.last = len(cfg.frequency_max_by_level) - 1
        if not 0 <= cfg.level <= self.last or len(cfg.tolerance_by_level) != self.last + 1:
            raise ValueError("Invalid initial level or mismatched curriculum tables")
        if not 0 < cfg.frequency_min <= min(cfg.frequency_max_by_level) or not 0 < cfg.promotion_hit_ratio <= 1:
            raise ValueError("Invalid frequency bounds or promotion ratio")
        self.level = torch.full((n, 1), cfg.level, device=device, dtype=torch.long)
        self.completed = torch.zeros_like(self.level, dtype=torch.bool)
        self.upper = torch.tensor(cfg.frequency_max_by_level, device=device)
        self.tolerance = torch.tensor(cfg.tolerance_by_level, device=device)

    def parameters(self, ids):
        c = self.cfg
        level = self.level[ids]
        stride = (c.stride_initial + level * c.stride_increment).clamp_max(c.stride_max)
        freq = c.frequency_min + torch.rand_like(stride) * (self.upper[level] - c.frequency_min)
        return stride, freq, self.tolerance[level]

    def update(self, ids, passed):
        if self.cfg.frozen:
            return
        level = self.level[ids]
        mastered = self.completed[ids] | ((level == self.last) & passed)
        self.completed[ids] = mastered
        next_level = (level + passed).clamp_max(self.last)
        if self.cfg.randomize_after_max_level:
            next_level = torch.where(mastered, torch.randint_like(level, self.last + 1), next_level)
        self.level[ids] = next_level
