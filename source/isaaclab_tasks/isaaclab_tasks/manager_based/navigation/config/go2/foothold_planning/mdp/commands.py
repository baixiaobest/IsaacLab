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
        self.speed_range = env.cfg.travel_speed_range_mps
        self.stride_range = env.cfg.stride_range_m
        self.evaluation_command = None
        self.rows = torch.arange(n, device=env.device)[:, None]

    def reset(self, ids, root, curriculum):
        stride, speed, tol = curriculum.parameters()
        direction_rad = self.direction_min
        if self.evaluation_command is not None:
            stride, speed, direction_rad = self.evaluation_command
        else:
            if self.direction_min != self.direction_max:
                direction_rad = root.new_empty(len(root)).uniform_(self.direction_min, self.direction_max)
            if self.speed_range is not None:
                speed = root.new_empty((len(root), 1)).uniform_(*self.speed_range)
            if self.stride_range is not None:
                stride = root.new_empty((len(root), 1)).uniform_(*self.stride_range)
        self.sequence[ids] = generate(root, self.offsets, stride, self.sequence.shape[1], direction_rad)
        self.target[ids] = self.sequence[ids, 0]
        self.speed[ids] = speed
        self.tol[ids] = tol
        self.level[ids] = curriculum.level
        angle = yaw(root[:, 3:7]) + direction_rad
        self.direction[ids] = torch.stack((angle.cos(), angle.sin()), 1)
        for v in (self.index, self.stall, self.history, self.steps, self.mean):
            v[ids] = 0

    def advance(self, hit, dt):
        self.index += hit
        self.stall = torch.where(hit, 0.0, self.stall + dt)
        self.target = self.sequence[self.rows, self.index.clamp_max(self.sequence.shape[1] - 1), self.legs]

    def sample_speed(self, vel):
        value = (vel[:, :2] * self.direction).sum(1, keepdim=True)
        self.history.scatter_(1, self.steps % 25, value)
        self.steps += 1
        self.mean = self.history.sum(1, keepdim=True) / self.steps.clamp_max(25)
        return value[:, 0]
