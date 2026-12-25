"""Run a bounded simulation check with both privileged and policy observations."""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Foothold-Planning-Unitree-Go2-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import gymnasium as gym
import torch
import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.manager_based.navigation.config.go2.foothold_planning.mdp import observations

cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
cfg.seed = 42
env = gym.make(args.task, cfg=cfg).unwrapped
with torch.inference_mode():
    obs, _ = env.reset()
    c = env.cmd
    assert obs["policy"].shape == (args.num_envs, 58) and obs["privileged"].shape == (args.num_envs, 20)
    env.forces.fill_(100.0)
    torch.testing.assert_close(observations.policy(env), obs["policy"])
    action = torch.zeros(args.num_envs, 12, device=env.device)
    for step in range(60):
        env.step(action)
        if step % 5 == 0:
            print("Standing", step, "foot forces", env.forces[0].norm(dim=-1), "cycles", env.metrics.cycles[0])
    print("Settled base height (m)", env.robot.data.root_pos_w[:, 2].mean().item())
    feet = env.robot.data.body_pos_w[:, env.feet]
    print(
        "standing XYZ relative to origin",
        (feet - env.scene.env_origins[:, None]).mean(0),
        "force",
        env.forces.norm(dim=-1).mean(0),
    )
    assert (feet[:, :, 2] - cfg.radius).abs().max() < 0.01
    assert env.contact.stance.all() and not c.index.any()
    assert not env.metrics.cycles.any(), "Reset settling produced false touchdowns"
    torch.testing.assert_close(
        (feet - env.scene.env_origins[:, None])[:, :, :2],
        c.offsets[None, :, :2].expand(args.num_envs, -1, -1),
        atol=0.01,
        rtol=0,
    )
    if c.segment_steps and c.probability and args.num_envs >= 2:
        # Hold a real, settled stance past the stall limit, then resume in one row only.
        ids = torch.arange(args.num_envs, device=env.device)
        c.plan[:, 0] = 0
        c.plan[:, 1] = 0
        c.plan[0, 1, :2] = torch.tensor([0.1, 2.5], device=env.device)
        c.expected[:] = (c.plan[:, :, 1] * c.durations).sum(1, keepdim=True)
        c.activate(ids, env.robot.data.root_state_w, 0)
        c.steps.zero_()
        target = c.target.clone()
        for _ in range(c.segment_steps - 1):
            _, reward, d, t, _ = env.step(action)
            assert torch.isfinite(reward).all() and not (d | t).any()
        assert c.placed.all() and not c.index.any() and not c.stall.any()
        torch.testing.assert_close(c.target, target)
        env.step(action)
        assert c.steps.eq(c.segment_steps).all() and not c.segment_age.any()
        assert c.speed[0].item() == 0.25 and not c.speed[1:].any()
        # Check the configured posture costs with moving and standing rows in the same batch.
        env.step(action.uniform_(-0.5, 0.5))
        action.zero_()
        data = env.robot.data
        orientation = env.reward_manager.get_term_cfg("foothold_orientation_l2")
        angular = env.reward_manager.get_term_cfg("ang_vel_xy_l2")
        assert env.reward_manager.get_term_cfg("base_height").weight == -100.0
        torch.testing.assert_close(
            orientation.weight * orientation.func(env, **orientation.params),
            -5.0 * data.projected_gravity_b[:, :2].square().sum(1),
        )
        torch.testing.assert_close(
            angular.weight * angular.func(env, **angular.params),
            -0.05 * data.root_ang_vel_b[:, :2].square().sum(1),
        )
        print("PASS moving and stationary posture costs")
        print("PASS stationary hold and command switch", c.segment_steps)
    # Exercise completion and timeout in the same reset batch.
    c.index[0] = cfg.length
    env.episode_length_buf.fill_(env.max_episode_length - 1)
    _, _, d, t, _ = env.step(action)
    assert d[0] and not t[0] and t[1:].all() and not c.index.any()
    if not cfg.schedule.frozen:
        assert c.level[0].item() == 1 and not c.level[1:].any()
        # A completed maximum-level row must keep randomizing after failure.
        env.schedule.level[0] = env.schedule.last
        env.reset(env_ids=torch.tensor([0], device=env.device))
        c.expected[0] = 50
        c.index[0] = cfg.length
        env.step(action)
        assert env.schedule.completed[0].item() and not env.schedule.completed[1:].any()
        env.episode_length_buf[0] = env.max_episode_length - 1
        env.step(action)
        assert env.schedule.completed[0].item()
    for i in range(args.steps):
        if i == args.steps // 2:
            old = c.steps.clone()
            env.reset(env_ids=torch.arange(0, args.num_envs, 2, device=env.device))
            assert not c.steps[::2].any() and torch.equal(c.steps[1::2], old[1::2])
        obs, r, d, t, _ = env.step(action.uniform_(-1, 1))
        assert not (d & t).any()
        assert all(torch.isfinite(x).all() for x in (*obs.values(), action, r, c.target, c.history))
        if cfg.max_step_difference is not None:
            assert ((c.index.amax(1) - c.index.amin(1)) <= cfg.max_step_difference).all()
        torch.testing.assert_close(c.speed, c.stride * c.frequency)
        assert ((c.index >= 0) & (c.index <= cfg.length)).all()
    print("PASS", args.steps, "steps, peak torch MiB", torch.cuda.max_memory_allocated() / 2**20)
env.close()
app.close()
