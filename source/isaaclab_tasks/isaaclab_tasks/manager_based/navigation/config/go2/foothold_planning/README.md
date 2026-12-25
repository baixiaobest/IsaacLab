# Go2 foothold-conditioned locomotion

The flat-plane task trains a Go2 to place each foot at an independent world target while tracking a soft speed command. The policy chooses when to lift and land. Target release uses a per-leg timer. The policy sees the commanded speed and current targets, with no additional timing observations. The training pipeline has passed short runs. Learned command following remains unverified.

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

Replace the example run and model with the intended checkpoint. Resume restores the policy, optimizer and normalization. Per-environment curriculum state starts fresh at `env.schedule.level` (default 0). Set `env.schedule.frozen=true` to hold the initial level.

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

Play uses 5 cm tolerance, direction from −180° to +180° relative to reset yaw, cadence from 1.5 to 4 Hz and spacing from 10 to 25 cm. Command speed equals spacing times frequency. For forward travel at 0.5 m/s, append these overrides to the Play command.

```bash
'env.frequency_range_hz=[2.5,2.5]' 'env.stride_range_m=[0.20,0.20]' 'env.travel_direction_range_deg=[0,0]'
```

Training and Play release the next target after a hit when at least one period has passed since activation and the leg can advance without exceeding the two-step lead. Waiting feet keep their completed targets, pause the stall timer and cannot earn additional rewards. A fresh liftoff is required to score the next target. Physical contacts can still occur faster than the command rate.

Orange, blue, purple and yellow show FL, FR, RL and RR targets. White shows foot surface points, green and red mark last confirmed hits and misses, and cyan marks the travel direction.

## Training contract

- `foothold_env_cfg.py` defines the flat plane, Go2, sensor, resets, 20 s episodes and weights. Ground friction is 1.0 and restitution is zero. The physical parameters are fixed.
- `foothold_generator.py` generates 80 sets per moving segment. Each foot starts one stride beyond its nominal stance. Each moving segment samples a travel angle uniformly from −180° to +180° relative to the yaw at activation. The path stays fixed in world space until the command changes. Set `env.travel_direction_range_deg` to narrow the range or use identical endpoints for a fixed angle. The evaluator supplies its own scenario angle. Only the four active targets enter observations. Each foot has its own timer. Finished legs hold their last target.
- `foothold_env.py` samples contacts after each 5 ms physics step. `mdp/touchdown.py` requires two consecutive samples above 5 N or below 2 N for stance or liftoff. Liftoff during the first 0.50 s of reset settling cannot arm scoring. For moving commands, scoring after liftoff uses the first confirmed contact's onset position and original target, even across a 20 ms policy boundary. A miss keeps the same target until a successful retry.
- The actor receives body linear and angular velocity, projected gravity, relative joint positions, joint velocities, previous action, four yaw-frame XYZ targets relative to the base and commanded speed (58). The critic adds true linear velocity, confirmed contacts, world contact forces and ground friction (78). Both MLPs use normalized inputs and 512/256/128 ELU hidden layers. The 12 desired joint positions equal the asset defaults plus 0.25 rad times the action.
- A hit requires horizontal error within tolerance. It earns 1 + 0.5 exp(−3D error² / tolerance²) once. A miss earns −0.15 with no accuracy bonus. A fall costs 5. Event terms cancel the reward manager's dt scaling. Continuous terms include speed tracking with weight 0.2 and width 0.3 m/s over a rolling 25-sample mean, slip, collision, torque, joint limits and action rate. Power is measured with zero reward weight.
- End reasons in priority order are physical failure (confirmed base force above 10 N or tilt above 60°), 4 s stall, active target beyond 0.8 m horizontally, all legs finished and timeout. Only timeout bootstraps.

### Support, height and swing timing

The five costs below start after 0.5 s of episode settling. Adjust the weights through `env.rewards.<term>.weight`. The first three apply during movement and standing. The last two apply only during movement.

| Term | Weight | Raw cost |
| --- | ---: | --- |
| `insufficient_support` | −2/s | 4 with zero supporting feet, 1 with one foot, 0 otherwise |
| `vertical_velocity` | −2/s | Squared vertical base velocity in world coordinates |
| `base_height` | −100/s | Squared deviation from `env.target_height` (0.30 m on the flat plane) |
| `waiting_liftoff` | −0.20/event | One per confirmed liftoff while holding a completed moving target |
| `short_swing` | −0.2/event | Squared fractional shortfall below `env.min_swing_ratio` (0.30 of the period) |

At 2.5 Hz, the minimum swing is 120 ms. A 60 ms swing costs 0.05 and a 120 ms swing costs zero. Timing starts at confirmed liftoff toward an active target and ends at confirmed touchdown. Both hits and misses count. The timer resets on command changes and episode resets. Swing speed and goal-to-hit delay are diagnostics only.

### Experiment B1 — torso posture

B1 increases the base height penalty from −50/s to −100/s and adds two costs at every policy step, including reset settling. Both apply during movement and standing. The height term retains its 0.5 s settling delay.

| Term | Weight | Raw cost |
| --- | ---: | --- |
| `foothold_orientation_l2` | −5/s | Squared sine of torso tilt relative to the horizontal foothold plane |
| `ang_vel_xy_l2` | −0.05/s | Sum of squared body-frame roll and pitch rates, excluding yaw |

All footholds currently lie on the ground plane at z = 0. For sloped terrain, use the local foothold plane as the reference for both orientation and height.

Use the variables defined above to train from scratch and evaluate the two checkpoints with identical settings.

```bash
python "$TRAIN" --task "$TASK" --num_envs 512 --max_iterations 1500 --seed 42 \
  --headless --logger tensorboard --run_name experiment_b1

BASE=logs/rsl_rl/FootholdPlanning/model_1499.pt
runs=("$LOG"/*_experiment_b1/model_1499.pt)
NEW=${runs[-1]}
CASES=4
for label in baseline experiment_b1; do
  checkpoint=$BASE
  if [ "$label" = experiment_b1 ]; then checkpoint=$NEW; fi
  for protocol in frequency stop; do
    n=512
    if [ "$protocol" = stop ]; then n=96; fi
    python "$PKG/scripts/evaluate.py" --headless --checkpoint "$checkpoint" \
      --protocol "$protocol" --batch_scenarios --episodes "$CASES" --num_envs "$n" \
      --seed 42 --out "logs/foothold_eval/experiment_b1/${CASES}_cases/$label/$protocol"
  done
done
```

Start with four cases per scenario. For the full comparison rerun the evaluation loop with `CASES=100`. The optional `--batch_scenarios` flag fills unused simulation slots with the next scenario. Use the same batching mode on both sides and check the manifest hashes.

### Stop and go commands

Training pre-samples two independent 10 s commands per 20 s episode. Each has a 10% probability of standing. Tune `env.command_resampling_time_s` and `env.stationary_probability`. The switch preserves physical state, elapsed time, level and cumulative moving hits. It restarts target timers, contact scoring and the speed averaging window. Play and the default moving evaluation keep their single moving command.

A stationary command sets speed to zero and holds four world-space goals. At reset the goals use the settled foot offsets. A mid-episode stop centers the nominal stance on the current base position and yaw. Feet already planted in tolerance earn the one-time completion and accuracy bonuses after settling, without lifting again. Reaching a goal never advances the stationary sequence. Stall detection pauses while fall, distance and timeout checks remain active.

- Hold pays up to 5 per second for the mean contact-weighted Gaussian placement accuracy across four feet, with horizontal error scaled by the current tolerance.
- Stillness pays up to 2 per second for low horizontal velocity (0.1 m/s scale). Stability pays up to 1 per second for low angular velocity (0.3 rad/s scale). These replace moving speed tracking during a stop.
- Each confirmed liftoff after placement costs 0.2. Shared penalties remain active. Monitor `Command/stationary_fraction`, `Stationary/liftoffs` and the per-term rewards.

### Curriculum

Each environment starts at level 0. Each moving segment samples frequency uniformly within the assigned level. Tune `Schedule` in `mdp/curriculum.py`.

| Level | Same-leg stride | Frequency | Tolerance |
| --- | --- | --- | --- |
| 0–1 | 10, 13 cm | 1.5–3 Hz | 7 cm |
| 2–3 | 16, 19 cm | 1.5–3.5 Hz | 7 cm |
| 4–5 | 22, 25 cm | 1.5–4 Hz | 7 cm |
| 6–7 | 25 cm | 1.5–4 Hz | 6, 5 cm |

Every leg must complete at least `ceil(0.70 × sum(segment_seconds × frequency_hz))` moving hits. The full planned horizon applies even on early termination. A 3 Hz segment followed by a stop requires 21 hits per leg. Stationary placements never count toward promotion and an entirely stationary episode cannot promote. Passing advances one level and failure keeps the current level. After passing level 7, that environment samples uniformly from all eight levels on every reset. Manual resets never promote.

### Diagnostics and evaluation

Monitor `Curriculum` for level fractions and progression, `Command` for sampled commands and `Gait` for actual cadence, cadence error, waiting contacts and step spread. The legacy `Frequency` group counts scored attempts only. Physical cadence excludes the first 0.50 s, counts all confirmed stance onsets and averages over legs. Waiting touchdowns sum over all four legs. Phase durations use complete phases only. Energy per meter uses positive net displacement along the command direction.

Default evaluation crosses eight directions with strides of 10, 15, 20 and 25 cm and frequencies of 1.5, 2.5, 3 and 4 Hz. All 128 scenarios use 5 cm tolerance, a 20 s horizon, scheduled advancement and a maximum lead of two steps. At 100 seeded cases per scenario a full evaluation runs 12,800 episodes. Use `--smoke --episodes 2 --num_envs 2` for two forward scenarios. Use `--protocol legacy` for the previous 72 speed/stride/direction scenarios with independent advancement, 64 targets and five hits per leg.

The `stop` protocol crosses the same eight directions with three stride/frequency pairs (10 cm at 1.5 Hz, 20 cm at 2.5 Hz and 25 cm at 4 Hz). Moving completion requires 70% of the planned 10 seconds of hits on every foot. The regular training switch activates a stationary command at 10 s. Fields prefixed `transition_` cover 10–11 s and `standing_` cover 11–20 s. Standing success requires surviving until timeout, mean horizontal speed below 0.05 m/s, airborne time below 1% and four-foot support above 90% during steady standing. Report reach rate, standing success among cases that reached the stop, and overall success requiring both moving completion and standing success.

Moving metrics exclude initial settling. Physical swing time covers all complete swings. Scored swing duration, period fraction, short-swing rate and speed cover only eligible attempts. Mean swing speed averages airborne foot samples and peak speed is the largest sample per episode. Goal-to-hit timing includes retries and starts at target activation. Diagonal and lateral support fractions use only two-foot support time. Simultaneous releases count once. Post-release rates measure flight or three distinct liftoffs over the next 100 ms, excluding windows interrupted by a reset or command switch.

The evaluator samples reset yaw offsets uniformly within ±15° from the supplied seed and reuses those cases in every scenario. `--episodes` sets the number of cases **per scenario**. Keep the simulator build, GPU, and batch size fixed when reproducing a run. The policy uses inference actions. Simulator floating-point repeatability can depend on the execution environment.

- `case_manifest.json` records the scenario commands, seeded reset offsets and rollout settings. `summary.json` records its SHA-256 and protocol version for ResearchAgent comparisons.
- `episodes.csv` records each case's termination and duration, per-foot placement, first-attempt measurements, achieved speed, speed error, lateral motion and yaw drift.
- `summary.json` reports completion on all four legs under the selected protocol, including completion without a fall through episode end. Fall, stall, target-too-far, sequence completion and timeout rates use all cases in a scenario. First-attempt hit rate and error use only observed first attempts. An undefined rate or error is null.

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
