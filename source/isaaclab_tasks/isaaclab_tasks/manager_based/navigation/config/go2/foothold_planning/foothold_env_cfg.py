import isaaclab.sim as sim
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG
from .mdp import observations as obs, rewards as rew, terminations
from .mdp.curriculum import Schedule
from .mdp.commands import switch_commands


@configclass
class Actions:
    joints = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)


@configclass
class Scene(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        ),
    )
    robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.0)
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim.DomeLightCfg(intensity=1500.0))


@configclass
class Policy(ObservationGroupCfg):
    features = ObservationTermCfg(func=obs.policy)


@configclass
class Privileged(ObservationGroupCfg):
    features = ObservationTermCfg(func=obs.privileged)


@configclass
class RewardsCfg:
    """Weights in manager summation order. Events pay once, rates pay per second."""

    # Placement events. Moving and stationary hits share completion and accuracy.
    completion = RewardTermCfg(func=rew.event, weight=1.0, params={"key": "completion"})
    accuracy = RewardTermCfg(func=rew.event, weight=0.5, params={"key": "accuracy"})
    miss = RewardTermCfg(func=rew.event, weight=-0.15, params={"key": "miss"})

    # Leaving a planted standing foot, tapping while waiting, and rushing a swing.
    liftoff = RewardTermCfg(func=rew.event, weight=-0.2, params={"key": "liftoff"})
    waiting_liftoff = RewardTermCfg(func=rew.event, weight=-0.20, params={"key": "waiting_liftoff"})
    short_swing = RewardTermCfg(func=rew.event, weight=-0.2, params={"key": "short_swing"})

    # Contact and actuator rates sampled at every physics tick.
    slip = RewardTermCfg(func=rew.rate, weight=-0.1, params={"key": "slip"})
    collision = RewardTermCfg(func=rew.rate, weight=-1.0, params={"key": "collision"})
    torque = RewardTermCfg(func=rew.rate, weight=-0.0002, params={"key": "torque"})
    power = RewardTermCfg(func=rew.rate, weight=0.0, params={"key": "power"})

    # Standing foot placement and shared body stability.
    hold = RewardTermCfg(func=rew.rate, weight=5.0, params={"key": "hold"})
    insufficient_support = RewardTermCfg(func=rew.rate, weight=-2.0, params={"key": "insufficient_support"})
    vertical_velocity = RewardTermCfg(func=rew.rate, weight=-2.0, params={"key": "vertical_velocity"})
    base_height = RewardTermCfg(func=rew.rate, weight=-100.0, params={"key": "base_height"})

    # Both command modes use the horizontal ground plane as the foothold reference.
    # On slopes, orientation and height will need the local plane normal and elevation.
    foothold_orientation_l2 = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-5.0)
    ang_vel_xy_l2 = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # Policy-step tracking, termination and regularization.
    speed = RewardTermCfg(func=rew.speed, weight=0.2)
    still = RewardTermCfg(func=rew.still, weight=2.0)
    stable = RewardTermCfg(func=rew.stable, weight=1.0)
    fall = RewardTermCfg(func=rew.fall, weight=-5.0)
    limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0)
    smooth = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc_l2 = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_vel_l2 = RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4)


@configclass
class FootholdEnvCfg(ManagerBasedRLEnvCfg):
    scene = Scene(num_envs=512, env_spacing=3.0)
    schedule = Schedule()
    length: int = 80
    command_resampling_time_s: float | None = 10.0
    stationary_probability: float = 0.10
    offsets = ((0.143, 0.170, 0.0), (0.143, -0.170, 0.0), (-0.279, 0.171, 0.0), (-0.279, -0.171, 0.0))
    travel_direction_range_deg: tuple[float, float] = (-180.0, 180.0)
    stride_range_m: tuple[float, float] | None = None
    scheduled_advancement: bool = True
    frequency_range_hz: tuple[float, float] | None = None
    max_step_difference: int | None = 2
    target_height: float = 0.30
    min_swing_ratio: float = 0.30
    radius: float = 0.022
    force_on: float = 5.0
    force_off: float = 2.0
    confirmation: int = 2
    settling_time: float = 0.50
    stall_timeout: float = 4.0
    max_distance: float = 0.8
    markers: bool = True
    observations = {"policy": Policy(), "privileged": Privileged()}
    actions = Actions()
    events = {
        "reset": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    }
    commands = {}
    curriculum = {}
    rewards = RewardsCfg()
    terminations = {
        k: TerminationTermCfg(func=terminations.reason, params={"key": k}, time_out=k == "timeout")
        for k in ("fall", "stall", "far", "success", "timeout")
    }

    def __post_init__(self):
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = 4
        self.sim.physics_material = self.scene.terrain.physics_material
        self.episode_length_s = 20.0
        self.configure_switch()

    def configure_switch(self):
        if self.command_resampling_time_s is not None:
            # Use integer policy ticks per row, independent of staggered episode resets.
            self.events["switch_commands"] = EventTermCfg(
                func=switch_commands, mode="interval", interval_range_s=(0., 0.), is_global_time=True
            )


@configclass
class FootholdEnvCfg_PLAY(FootholdEnvCfg):
    command_resampling_time_s: float | None = None
    stationary_probability: float = 0.0
    travel_direction_range_deg: tuple[float, float] = (-180.0, 180.0)
    frequency_range_hz: tuple[float, float] | None = (1.5, 4.0)
    stride_range_m: tuple[float, float] | None = (0.10, 0.25)

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.schedule.frozen = True
        self.schedule.level = 7
