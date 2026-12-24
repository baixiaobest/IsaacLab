# Go2 foothold-conditioned locomotion

The flat-plane task trains a Go2 to place each foot at an independent world target while tracking a soft speed command. The policy chooses when to lift and land. There is no clock, leg ordering, prescribed swing, air-time reward or terrain scan. The training pipeline has passed short runs. Learned command following remains unverified.

## Run from the IsaacLab repository root

Use the Isaac Lab Python environment. On the validation machine, `conda activate isaaclab` sources Isaac Sim's environment setup.

```bash
TASK=Isaac-Foothold-Planning-Unitree-Go2-v0
PLAY=Isaac-Foothold-Planning-Unitree-Go2-Play-v0
PKG=source/isaaclab_tasks/isaaclab_tasks/manager_based/navigation/config/go2/foothold_planning
TRAIN=scripts/reinforcement_learning/rsl_rl/train.py
LOG=logs/rsl_rl/go2_foothold_planning

python -m pytest "$PKG/tests" -q
python "$PKG/scripts/smoke.py" --task "$TASK" --num_envs 16 --steps 1000 --headless
python "$TRAIN" --task "$TASK" --num_envs 64 --max_iterations 2 --headless

# Sustained experiment, intentionally outside smoke validation
python "$TRAIN" --task "$TASK" --num_envs 512 --max_iterations 5000 --logger tensorboard --seed 42 --headless
tensorboard --logdir "$LOG"
```

Training shows foothold markers in the Isaac Sim viewport and in recordings made with `--video`. For a live viewport, launch without `--headless`. Pass `env.markers=false` to hide the markers.

Use `--logger wandb --log_project_name go2_foothold_planning` for an authenticated W&B setup. Each training run saves resolved configuration in its params directory.

### Resume, play and evaluate

Replace the example run and model with the intended checkpoint. For resume, use the **level at checkpoint time** from the initial config and the run's `levels.jsonl` promotion records (policy steps since that run began, 24 per iteration). Resume restores the network, optimizer and normalization through RSL-RL. The promotion window restarts empty. A level override is required to continue beyond level zero. Use `env.schedule.frozen=true` to train at a fixed level.

```bash
RUN=2026-12-24_18-25-33
MODEL=model_1.pt
LEVEL=0
CHECKPOINT="$LOG/$RUN/$MODEL"
python "$TRAIN" --task "$TASK" --resume --load_run "$RUN" --checkpoint "$MODEL" \
    --num_envs 512 --headless env.schedule.level="$LEVEL"

python scripts/reinforcement_learning/rsl_rl/play.py --task "$PLAY" \
    --num_envs 4 --checkpoint "$CHECKPOINT"

python "$PKG/scripts/evaluate.py" --task "$PLAY" --checkpoint "$CHECKPOINT" \
    --num_envs 16 --episodes 100 --seed 42 --headless --out "$LOG/$RUN/eval"
```

## Interactive Play commands

Play uses level 7 tolerance and samples direction (−180° to +180° relative to reset yaw) and speed (0.25–0.50 m/s) once per episode. Set `--seed` for repeatable sampling. Tune these controls in `FootholdEnvCfg_PLAY` or pass the corresponding `env.` overrides to Play.

- `step_frequency_hz=2.5` sets the per-leg command rate. With `speed_dependent_spacing=True`, same-leg spacing equals speed divided by frequency (10–20 cm). Disable it to use `stride_range_m`.
- `scheduled_advancement=True` keeps each goal visible for at least 0.4 s from activation. A late hit can advance immediately. A miss keeps the same target. The timer starts at reset for the first target.
- `max_step_difference=1` holds leading legs until the slowest leg catches up. A waiting foot cannot score again or accumulate stall time. Each newly active target requires a fresh liftoff.

These controls limit target progression. Physical foot contacts can still occur faster. At 2.5 Hz the 20 s Play episode ends before all 64 targets per leg can be released. Training and the paired evaluator retain immediate independent advancement.

To reproduce the original Play commands, append the following overrides to the Play command.

```bash
env.scheduled_advancement=false env.speed_dependent_spacing=false env.max_step_difference=null 'env.travel_speed_range_mps=[0.25,1.0]'
```

Orange, blue, purple and yellow show FL, FR, RL and RR targets. White shows foot surface points, green and red mark last confirmed hits and misses, and cyan marks the travel direction.

## Training contract

- `foothold_env_cfg.py` defines the flat plane, Go2, sensor, resets, 20 s episodes and weights. Ground friction is 1.0 and restitution is zero. No disturbances or randomization are active.
- `foothold_generator.py` generates 64 sets in reset heading coordinates. Each foot starts one stride beyond its nominal stance. Training samples one travel angle uniformly from −180° to +180° relative to each robot’s reset yaw. The sampled path remains fixed in world space until that environment resets. Set `env.travel_direction_range_deg` to narrow the range or use identical endpoints for a fixed angle. The evaluator supplies its own scenario angle. Only the four active targets enter observations. Each successful foot advances alone. Finished legs hold their last target.
- `foothold_env.py` samples contacts after each 5 ms physics step. `mdp/touchdown.py` requires two consecutive samples above 5 N or below 2 N for stance or liftoff. Liftoff during the first 0.50 s of reset settling cannot arm scoring. After liftoff, scoring uses the first confirmed contact's onset position and original target, even across a 20 ms policy boundary. A miss keeps the same target until a successful retry.
- The actor receives body linear and angular velocity, projected gravity, relative joint positions, joint velocities, previous action, four yaw-frame XYZ targets relative to the base and commanded speed (58). The critic adds true linear velocity, confirmed contacts, world contact forces and ground friction (78). Both MLPs use normalized inputs and 512/256/128 ELU hidden layers. The 12 desired joint positions equal the asset defaults plus 0.25 rad times the action.
- A hit requires horizontal error within tolerance. It earns 1 + 0.5 exp(−3D error² / tolerance²) once. A miss earns −0.05 with no accuracy bonus. A fall costs 5. Event terms cancel the reward manager's dt scaling. Continuous terms include speed tracking with weight 0.2 and width 0.3 m/s over a rolling 25-sample mean, slip, collision, torque, joint limits and action rate. Power is measured with zero reward weight.
- End reasons in priority order are physical failure (confirmed base force above 10 N or tilt above 60°), 4 s stall, active target beyond 0.8 m horizontally, all legs finished and timeout. Only timeout bootstraps.

### Curriculum

Tune `Schedule` in `mdp/curriculum.py`. Commanded speed ramps from 0.125 to 1.0 m/s across the five stride increases, then stays at 1.0 m/s while tolerance tightens.

| Level | Same-leg stride | Speed | Tolerance and sigma |
| --- | --- | --- | --- |
| 0–5 | 10 to 20 cm in 2 cm increments | 0.125 to 1.0 m/s | 7 cm |
| 6 | 20 cm | 1.0 m/s | 6 cm |
| 7 | 20 cm | 1.0 m/s | 5 cm |

Promote when 80 of the latest 100 eligible episodes have at least five hits on every leg. Failures count. Exclude manual resets, shortened startup episodes and old-level trials. Clear the window at promotion and apply new settings to resetting rows only. The level stays fixed throughout an episode.

### Diagnostics and evaluation

TensorBoard groups include Placement, Motion, Frequency, Duty, Stall, Schedule, Raw and per-term rewards. Placement ratios pool events within each reset batch. Zero-attempt batches report zero success and omit undefined errors. Inspect counts alongside ratios. Frequent stalls, index spread, speed overshoot and high miss frequency deserve attention before increasing difficulty.

Evaluation crosses three commanded speeds (0.25, 0.50 and 1.0 m/s), three same-leg strides (0.10, 0.15 and 0.20 m), and eight travel directions (0°, ±45°, ±90°, ±135° and 180°) for 72 scenarios. The travel direction is relative to the robot yaw at reset and remains fixed in world coordinates. Each target translates its foot's nominal stance along that direction. The simulator uses a 5 cm placement tolerance and the same 20 s limit in every scenario.

The evaluator samples reset yaw offsets uniformly within ±15° from the supplied seed and reuses those cases in every scenario. `--episodes` sets the number of cases **per scenario**. Keep the simulator build, GPU, and batch size fixed when reproducing a run. The policy uses inference actions. Simulator floating-point repeatability can depend on the execution environment.

- `case_manifest.json` records the scenario commands, seeded reset offsets and rollout settings. `summary.json` records its SHA-256 and protocol version for ResearchAgent comparisons.
- `episodes.csv` records each case's termination and duration, per-foot placement, first-attempt measurements, achieved speed, speed error, lateral motion and yaw drift.
- `summary.json` reports five-hit completion on all four legs, including completion without a fall through episode end. Fall, stall, target-too-far, sequence completion and timeout rates use all cases in a scenario. First-attempt hit rate and error use only observed first attempts. An undefined rate or error is null.

## Training and legacy evaluation validation on 2026-12-24

Isaac Sim 4.5, RTX 4060 Laptop GPU, local Isaac Lab and RSL-RL checkout.

- Ten CPU tensor tests passed. The local pytest configuration limits discovery so Isaac Sim need not start.
- The simulator check passed 16 environments and 1,000 bounded random policy steps, including partial resets. Foot articulation indices were [15, 16, 17, 18] and sensor indices [4, 8, 14, 18]. Both are resolved by name each launch.
- After 60 zero-action steps, measured XY relative to the reset origin was (0.143, ±0.170) m in front and (−0.279, ±0.171) m behind. The USD collision sphere radius is 22 mm. Settled center heights were 23.5–23.6 mm and contact force magnitudes averaged 33.7 N front and 38.4 N rear. Scoring subtracts the radius along world Z on the plane.
- Two PPO iterations produced finite losses at each size. Sampled process GPU memory via nvidia-smi was 2,949 MiB at 64, 3,061 MiB at 256 and 3,171 MiB at 512. These are short-run samples. The runner printed 58 and 78 model inputs and 12 actor outputs. A 64-environment checkpoint loaded and trained for two additional iterations.

- The 512-environment checkpoint above loaded for four-environment rendered play, two extra PPO iterations at 64 environments and two trials per evaluation scenario. The play check used `--headless --video --video_length 10`. Run rendering and training separately on this GPU. Overlapping a rendered run, smoke test and PPO exhausted GPU memory.
- The initial detector counted reset bounce as attempts. A 0.20 s guard was insufficient. The final 0.50 s guard passed the standing assertion and both zero-action trials recorded zero attempts. The short-run nominal policy also made zero attempts and stalled after 4 s. The random baseline averaged 64 attempts. Response gain is undefined without paired landings. The checkpoint predates the settling correction. Start a fresh run for learning experiments.

## Future experiments

Keep terrain independent of command difficulty. Once fixed forward tracking works, add independent per-foot noise, varied stride and speed, stance dimensions, lateral/backward commands and turns. Validate paired responses before claiming spatial conditioning. Train roughness and slopes separately, with collision-surface height queries, normals and patch bounds, before mixing terrain or adding disturbances. The current generator assumes a horizontal plane at world Z = 0.
