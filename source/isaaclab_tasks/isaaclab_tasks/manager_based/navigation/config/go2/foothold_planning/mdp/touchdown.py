import torch

from .rewards import accuracy


class Contacts:
    """Hysteretic stance detection. Only a confirmed liftoff arms scoring."""

    def __init__(self, n, device):
        shape = (n, 4)
        self.stance = torch.zeros(shape, dtype=torch.bool, device=device)
        self.armed = self.stance.clone()
        self.count = torch.zeros(shape, dtype=torch.long, device=device)
        self.point = torch.zeros(*shape, 3, device=device)
        self.goal = self.point.clone()

    def reset(self, ids):
        for tensor in vars(self).values():
            tensor[ids] = 0

    def sample(self, force, pos, target, active, tol, on=5.0, off=2.0, samples=2, settled=True):
        candidate = torch.where(self.stance, force < off, force > on)
        onset = (candidate & ~self.stance & (self.count == 0)).unsqueeze(-1)
        self.point = torch.where(onset, pos, self.point)
        self.goal = torch.where(onset, target, self.goal)
        change = candidate & (self.count + 1 >= samples)
        self.count = torch.where(candidate & ~change, self.count + 1, 0)
        attempt = change & ~self.stance & self.armed & active
        self.armed = torch.where(change, self.stance & settled, self.armed)
        self.stance ^= change
        delta = self.point - self.goal
        xy = delta[:, :, :2].norm(dim=-1)
        error = delta.norm(dim=-1)
        hit = attempt & (xy <= tol)
        return attempt, hit, accuracy(hit, error, tol), xy, delta[:, :, 2].abs(), error
