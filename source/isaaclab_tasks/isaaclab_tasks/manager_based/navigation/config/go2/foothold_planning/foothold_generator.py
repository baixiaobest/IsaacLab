import math

import torch

LEGS = ("FL", "FR", "RL", "RR")


def leg_ids(names):
    return [names.index(leg + "_foot") for leg in LEGS]


def yaw(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate(points, angle):
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    x, y, z = points.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y, z), -1)


def generate(root, offsets, stride, length, direction_rad=0.0):
    local = offsets.repeat(len(root), length, 1)
    distance = stride * torch.arange(1, length + 1, device=root.device).repeat_interleave(4)
    local[:, :, 0] += distance * math.cos(direction_rad)
    local[:, :, 1] += distance * math.sin(direction_rad)
    world = rotate(local, yaw(root[:, 3:7]))
    world[:, :, :2] += root[:, None, :2]
    return world.reshape(len(root), length, 4, 3)
