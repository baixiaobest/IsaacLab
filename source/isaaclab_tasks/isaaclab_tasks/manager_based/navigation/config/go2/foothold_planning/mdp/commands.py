from math import ceil, radians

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
        self.swing_ticks = zeros(4).long()
        self.swing_speed_sum = zeros(4)
        self.swing_peak = zeros(4)
        self.goal_ticks = zeros(4)
        self.release_history = zeros(max(1, round(.1 / self.physics_dt))).bool()
        self.stop_evaluation = False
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
        # Reset offsets include the backward shift as Go2 settles onto the plane.
        # At a mid-episode stop the base is already settled. Center the stance on it.
        self.stance_center = self.offsets[:, :2].mean(0)
        self.legs = torch.arange(4, device=env.device)
        self.direction_min, self.direction_max = map(radians, env.cfg.travel_direction_range_deg)
        self.stride_range = env.cfg.stride_range_m
        self.interval = getattr(env.cfg, "command_resampling_time_s", None)
        self.probability = getattr(env.cfg, "stationary_probability", 0.)
        if not 0 <= self.probability <= 1:
            raise ValueError("stationary_probability must be between zero and one")
        self.horizon = getattr(env.cfg, "episode_length_s", 20.)
        self.segment_steps = 0
        count = 1
        if self.interval is not None:
            self.segment_steps = round(self.interval / env.step_dt)
            if self.segment_steps < 1 or abs(self.interval - self.segment_steps * env.step_dt) > 1e-6:
                raise ValueError("Command interval must be a positive whole number of policy steps")
            count = ceil(self.horizon / self.interval)
        self.plan = zeros(count, 3)  # stride, frequency, direction relative to yaw at activation
        self.durations = torch.full((count,), self.interval or self.horizon, device=env.device, dtype=torch.float32)
        self.durations[-1] = self.horizon - (count - 1) * (self.interval or self.horizon)
        self.expected = zeros(1)
        self.prior_hits = torch.zeros_like(self.index)
        self.stationary = zeros(1).bool()
        self.placed = torch.zeros_like(self.waiting)
        self.segment_age = zeros(1).long()
        self.evaluation_command = None
        self.rows = torch.arange(n, device=env.device)[:, None]

    def reset(self, ids, root, curriculum):
        self.steps[ids] = 0
        self.index[ids] = 0
        self.prior_hits[ids] = 0
        self.level[ids] = curriculum.level[ids]
        self.tol[ids] = curriculum.tolerance[curriculum.level[ids]]
        if self.evaluation_command is not None:
            self.tol[ids] = curriculum.cfg.tolerance_by_level[-1]
        for segment in range(self.plan.shape[1]):
            if self.evaluation_command is not None:
                if self.stop_evaluation and segment:
                    self.plan[ids, segment] = 0
                    continue
                if isinstance(self.evaluation_command, torch.Tensor):
                    self.plan[ids, segment] = self.evaluation_command[ids]
                    continue
                stride, speed, angle = self.evaluation_command
                self.plan[ids, segment] = root.new_tensor([stride, speed / stride, angle])
                continue
            stride, frequency, _ = curriculum.parameters(ids)
            if self.frequency_range is not None:
                frequency.uniform_(*self.frequency_range)
            if self.stride_range is not None:
                stride.uniform_(*self.stride_range)
            angle = torch.empty_like(stride).uniform_(self.direction_min, self.direction_max)
            if self.probability:
                stop = torch.rand_like(frequency) < self.probability
                frequency.masked_fill_(stop, 0.)
                stride.masked_fill_(stop, 0.)
            self.plan[ids, segment] = torch.cat((stride, frequency, angle), dim=1)
        self.expected[ids] = (self.plan[ids, :, 1] * self.durations).sum(1, keepdim=True)
        self.activate(ids, root, 0, initial=True)

    def activate(self, ids, root, segment, *, initial=False):
        """Anchor the new sequence at the current pose without resetting the episode."""
        self.prior_hits[ids] += self.index[ids]
        stride, frequency, direction_rad = self.plan[ids, segment].unbind(-1)
        stride = stride[:, None]
        frequency = frequency[:, None]
        self.frequency[ids] = frequency
        self.stationary[ids] = frequency == 0
        self.placed[ids] = False
        for state in (self.swing_ticks, self.swing_speed_sum, self.swing_peak, self.goal_ticks, self.release_history):
            state[ids] = 0
        self.stride[ids] = stride
        self.speed[ids] = frequency * stride
        if self.timed:
            ticks = (1 / self.physics_dt) / frequency.clamp_min(1e-6)
            self.period_ticks[ids] = torch.where(frequency > 0, ticks.ceil(), 0).long()
        if self.gated:
            self.waiting[ids] = False
            self.age[ids] = 0
        if not initial:
            anchor = root.clone()
            angle = yaw(root[:, 3:7])
            x, y = self.stance_center
            center = torch.stack((x * angle.cos() - y * angle.sin(), x * angle.sin() + y * angle.cos()), dim=1)
            anchor[:, :2] -= center * self.stationary[ids]
            root = anchor
        self.sequence[ids] = generate(root, self.offsets, stride, self.sequence.shape[1], direction_rad)
        self.target[ids] = self.sequence[ids, 0]
        angle = yaw(root[:, 3:7]) + direction_rad
        self.direction[ids] = torch.stack((angle.cos(), angle.sin()), 1)
        for v in (self.index, self.stall, self.history, self.segment_age, self.mean):
            v[ids] = 0

    @property
    def active(self):
        unfinished = (self.index < self.sequence.shape[1]) & ~self.stationary
        return unfinished & ~self.waiting if self.gated else unfinished

    def advance(self, hit, dt):
        self.index += hit
        self.stall = torch.where(hit | self.stationary, 0.0, self.stall + dt)
        displayed = self.index
        release = hit & (self.index < self.sequence.shape[1])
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
        return release

    def sample_speed(self, vel):
        value = (vel[:, :2] * self.direction).sum(1, keepdim=True)
        self.history.scatter_(1, self.segment_age % 25, value)
        self.segment_age += 1
        self.steps += 1
        self.mean = self.history.sum(1, keepdim=True) / self.segment_age.clamp_max(25)
        return value[:, 0]


def switch_commands(env, env_ids):
    """Interval event runs after reward/reset and before the next observation."""
    c = env.cmd
    if not c.segment_steps or (c.evaluation_command is not None and not c.stop_evaluation):
        return
    segment = c.steps[:, 0] // c.segment_steps
    due = (c.segment_age[:, 0] == c.segment_steps) & (segment < c.plan.shape[1])
    ids = due.nonzero(as_tuple=True)[0]
    if ids.numel():
        c.activate(ids, env.robot.data.root_state_w[ids], segment[ids])
        # Preserve real contact state but discard liftoffs and pending samples for the old target.
        env.contact.armed[ids] = False
        env.contact.count[ids] = 0
        env.marker_kind[ids] = 0
