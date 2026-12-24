import torch
from ..foothold_generator import rotate, yaw


def policy(env):
    d = env.robot.data
    relative = rotate(env.cmd.target - d.root_pos_w[:, None], -yaw(d.root_quat_w))
    return torch.cat(
        (
            d.root_lin_vel_b,
            d.root_ang_vel_b,
            d.projected_gravity_b,
            d.joint_pos - d.default_joint_pos,
            d.joint_vel,
            env.action_manager.action,
            relative.flatten(1),
            env.cmd.speed,
        ),
        1,
    )


def privileged(env):
    friction = torch.full_like(env.cmd.speed, env.cfg.scene.terrain.physics_material.dynamic_friction)
    return torch.cat((env.robot.data.root_lin_vel_b, env.contact.stance, env.forces.flatten(1), friction), 1)
