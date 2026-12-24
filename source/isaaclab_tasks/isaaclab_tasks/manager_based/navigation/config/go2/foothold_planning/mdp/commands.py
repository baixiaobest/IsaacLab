from math import radians

import torch
from ..foothold_generator import generate, yaw


class Commands:
    def __init__(self, env):
        n = env.num_envs

        def zeros(*shape):
            return torch.zeros(n, *shape, device=env.device)

        self.sequence = zeros(env.cfg.length, 4, 3)
        self.index = zeros(4).long()
        self.frequency = zeros(1)
        self.stride = zeros(1)
        self.frequency_range = env.cfg.frequency_range_hz
        if self.frequency_range is not None and not 0 < self.frequency_range[0] <= self.frequency_range[1]:
            raise ValueError("Invalid frequency_range_hz")
        self.max_gap = env.cfg.max_step_difference
        if self.max_gap is not None and (not isinstance(self.max_gap, int) or self.max_gap < 1):
            raise ValueError("max_step_difference must be a positive integer or None")
        self.timed = env.cfg.scheduled_advancement
        self.physics_dt = env.physics_dt
        self.period_ticks = zeros(1).long()
        self.gated = self.timed or self.max_gap is not None
        # index counts successes. While waiting, display the previous (completed) goal.
        self.waiting = torch.zeros_like(self.index, dtype=torch.bool)
        self.age = torch.zeros_like(self.index)
        self.target = zeros(4, 3)
        self.level = zeros(1).long()
        self.speed = zeros(1)
        self.tol = zeros(1).fill_(0.07)
        self.direction = zeros(2)
        self.stall = zeros(4)
        self.history = zeros(25)
        self.steps = zeros(1).long()
        self.mean = zeros(1)
        self.offsets = torch.tensor(env.cfg.offsets, device=env.device)
        self.legs = torch.arange(4, device=env.device)
        self.direction_min, self.direction_max = map(radians, env.cfg.travel_direction_range_deg)
        self.stride_range = env.cfg.stride_range_m
        self.evaluation_command = None
        self.rows = torch.arange(n, device=env.device)[:, None]

    def reset(self, ids, root, curriculum):
        direction_rad = self.direction_min
        if self.evaluation_command is not None:
            stride, speed, direction_rad = self.evaluation_command
            frequency = speed / stride
            tol = curriculum.cfg.tolerance_by_level[-1]
        else:
            stride, frequency, tol = curriculum.parameters(ids)
            if self.direction_min != self.direction_max:
                direction_rad = root.new_empty(len(root)).uniform_(self.direction_min, self.direction_max)
            if self.frequency_range is not None:
                frequency.uniform_(*self.frequency_range)
            if self.stride_range is not None:
                stride.uniform_(*self.stride_range)
            speed = stride * frequency
        self.frequency[ids] = frequency
        self.stride[ids] = stride
        if self.timed:
            self.period_ticks[ids] = ((1 / self.physics_dt) / self.frequency[ids]).ceil().long()
        if self.gated:
            self.waiting[ids] = False
            self.age[ids] = 0
        self.sequence[ids] = generate(root, self.offsets, stride, self.sequence.shape[1], direction_rad)
        self.target[ids] = self.sequence[ids, 0]
        self.speed[ids] = speed
        self.tol[ids] = tol
        self.level[ids] = curriculum.level[ids]
        angle = yaw(root[:, 3:7]) + direction_rad
        self.direction[ids] = torch.stack((angle.cos(), angle.sin()), 1)
        for v in (self.index, self.stall, self.history, self.steps, self.mean):
            v[ids] = 0

    @property
    def active(self):
        unfinished = self.index < self.sequence.shape[1]
        return unfinished & ~self.waiting if self.gated else unfinished

    def advance(self, hit, dt):
        self.index += hit
        self.stall = torch.where(hit, 0.0, self.stall + dt)
        displayed = self.index
        if self.gated:
            self.age += 1
            self.waiting |= hit
            self.stall.masked_fill_(self.waiting, 0.0)
            # All four counts already include this physics tick's simultaneous hits.
            release = self.waiting & (self.age >= self.period_ticks) & (self.index < self.sequence.shape[1])
            if self.max_gap is not None:
                release &= self.index < self.index.amin(dim=1, keepdim=True) + self.max_gap
            self.age.masked_fill_(release, 0)
            self.waiting &= ~release
            displayed = self.index - self.waiting.long()
        self.target = self.sequence[self.rows, displayed.clamp_max(self.sequence.shape[1] - 1), self.legs]

    def sample_speed(self, vel):
        value = (vel[:, :2] * self.direction).sum(1, keepdim=True)
        self.history.scatter_(1, self.steps % 25, value)
        self.steps += 1
        self.mean = self.history.sum(1, keepdim=True) / self.steps.clamp_max(25)
        return value[:, 0]
