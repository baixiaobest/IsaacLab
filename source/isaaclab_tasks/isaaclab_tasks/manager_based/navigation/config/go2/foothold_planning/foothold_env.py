import torch
from isaaclab.envs import ManagerBasedRLEnv
from .foothold_generator import leg_ids, yaw
from .mdp.commands import Commands
from .mdp.curriculum import Curriculum
from .mdp.touchdown import Contacts
from .mdp.terminations import classify
from .mdp.metrics import Metrics
from .mdp.rewards import gait_costs, stationary_contact


class FootholdEnv(ManagerBasedRLEnv):
    def load_managers(self):
        self.robot = self.scene["robot"]
        self.sensor = self.scene["contacts"]
        self.feet = leg_ids(self.robot.body_names)
        self.sensors = leg_ids(self.sensor.body_names)
        self.base = self.sensor.body_names.index("base")
        self.forbidden = [
            i for i, n in enumerate(self.sensor.body_names) if n.endswith(("_calf", "_thigh")) or n == "base"
        ]
        print("Go2 joints", self.robot.joint_names, "feet", self.feet, self.sensors)
        assert self.robot.num_joints == 12
        self.cmd = Commands(self)
        self.contact = Contacts(self.num_envs, self.device)
        self.schedule = Curriculum(self.cfg.schedule, self.num_envs, self.device)
        self.base_count = torch.zeros_like(self.episode_length_buf)
        self.fallen = self.base_count.bool()
        self.forces = torch.zeros_like(self.cmd.target)
        if self.cfg.min_swing_ratio <= 0:
            raise ValueError("min_swing_ratio must be positive")
        events = ("completion", "accuracy", "miss", "liftoff", "waiting_liftoff", "short_swing")
        self.events = {k: torch.zeros(self.num_envs, device=self.device) for k in events}
        rates = ("power", "torque", "slip", "collision", "hold", "insufficient_support", "vertical_velocity", "base_height")
        self.rates = {k: torch.zeros_like(self.events["miss"]) for k in rates}
        self.metrics = Metrics(self)
        self.display = None
        self.marker_point = torch.zeros_like(self.cmd.target)
        self.marker_kind = torch.zeros_like(self.cmd.index)
        self.record = False
        self.trace = []
        super().load_managers()

    def _update_extras(self):
        # Avoid re-logging the last reset batch during steps with no resets.
        self.extras["log"] = {}

    manual = False

    def reset(self, **kwargs):
        self.manual = True
        try:
            return super().reset(**kwargs)
        finally:
            self.manual = False

    def _reset_idx(self, env_ids):
        stats = self.metrics.finish(self, env_ids)
        super()._reset_idx(env_ids)
        self.extras["log"].update(stats)
        self.cmd.reset(env_ids, self.robot.data.root_state_w[env_ids], self.schedule)
        self.contact.reset(env_ids)
        self.forces[env_ids] = 0
        self.marker_kind[env_ids] = 0
        self.base_count[env_ids] = 0
        self.fallen[env_ids] = False

    def _post_physics_step(self):
        cfg = self.cfg
        draw_markers = cfg.markers and (self.sim.has_gui() or self.render_mode == "rgb_array")
        c = self.cmd
        d = self.robot.data
        if (self._sim_step_counter - 1) % cfg.decimation == 0:
            for v in (*self.events.values(), *self.rates.values()):
                v.zero_()
            self.fallen.zero_()
            self.trace.clear()
        force = self.sensor.data.net_forces_w
        self.forces = force[:, self.sensors]
        self.base_count = torch.where(force[:, self.base].norm(dim=-1) > 10, self.base_count + 1, 0)
        self.fallen |= self.base_count >= 2
        pos = d.body_pos_w[:, self.feet]
        pos[:, :, 2] -= cfg.radius
        settled = c.steps >= round(cfg.settling_time / self.step_dt)
        if c.gated:
            # A liftoff while holding a completed goal cannot arm its successor.
            settled = settled & ~c.waiting
        was_stance = self.contact.stance.clone()
        attempt, hit, accuracy, xy, z, error = self.contact.sample(
            self.forces.norm(dim=-1),
            pos,
            c.target,
            c.active,
            c.tol,
            cfg.force_on,
            cfg.force_off,
            cfg.confirmation,
            settled=settled,
        )
        if c.probability or c.stop_evaluation:
            stationary_contact(self, pos, was_stance)
        if draw_markers:
            self.marker_point = torch.where(attempt[..., None], self.contact.point, self.marker_point)
            self.marker_kind = torch.where(attempt, 6 - hit.long(), self.marker_kind)
        if self.record:
            self.trace.append((attempt, hit, c.index.clone(), self.contact.point, self.contact.goal))
        self.events["completion"] += hit.sum(1)
        self.events["accuracy"] += accuracy.sum(1)
        self.events["miss"] += (attempt & ~hit).sum(1)
        vel = d.body_lin_vel_w[:, self.feet]
        gait_costs(self, was_stance, attempt, hit, vel)
        slip = (vel[..., :2].norm(dim=-1) * self.contact.stance).sum(1)
        power = (d.applied_torque * d.joint_vel).abs().sum(1)
        self.rates["power"] += power
        self.rates["slip"] += slip
        self.rates["torque"] += d.applied_torque.square().sum(1)
        self.rates["collision"] += (force[:, self.forbidden].norm(dim=-1) > 10).sum(1)
        self.metrics.sample(self, attempt, xy, z, error, slip, power, was_stance)
        release = c.advance(hit, self.physics_dt)
        self.metrics.gait.release(c, release)
        self.metrics.track_spread(c.index)
        if self._sim_step_counter % cfg.decimation == 0:
            speed = c.sample_speed(d.root_lin_vel_w)
            if self.record:
                # Snapshot motion before the manager resets terminated environments.
                self.last_velocity = d.root_lin_vel_w[:, :2].clone()
                self.last_yaw = yaw(d.root_quat_w)
            self.metrics.step(self, speed)
            classify(self)
            if draw_markers:
                if self.display is None:
                    from .visualization import Display

                    self.display = Display()
                self.display.draw(self, pos)
