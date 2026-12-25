# SwarmStream: Extending Streaming Reinforcement Learning to Multi-Agent UAVs

<p align="center"><a href="https://sheepseb.github.io/SwarmStream/static/videos/swarmstream.mp4"><img src="docs/media/video_poster.jpg" width="720" alt="Play the SwarmStream video: flights on formation tracking, waypoints and landing, then learning curves, robustness and update times"></a></p>
<p align="center"><sub>The three tasks and the results in a minute and a half. All flights are in simulation.
<a href="https://sheepseb.github.io/SwarmStream/static/videos/swarmstream.mp4">Watch the video</a> or visit the <a href="https://sheepseb.github.io/SwarmStream/">project page</a>.</sub></p>

SwarmStream trains teams of drones with **streaming actor-critic** (Stream AC(λ)). It learns from each environment
step once, as it arrives, with no replay buffer or batches, so memory and compute per step stay constant. Each drone
is a Skydio X2 in MuJoCo, flown with velocity commands at 20 Hz. It observes only its own camera's bounding box of
the target and its teammates' positions.

- **iStream-AC** (`IndependentStreamAC`): every drone has its own actor, critic and TD error.
- **cStream-AC** (`CentralizedStreamAC`): every drone has its own actor, and all share the TD error of one critic
  that sees the joint state.
- **IPPO** and **MAPPO**: the batch baselines, with a local or a centralised critic.

The Python package and commands keep the project's earlier name, `streampilot`.

**Contents:** [Results](#results) · [Videos](#videos) · [Experiments](#experiments) ·
[Environments](#environments) · [Training](#training) · [Tests](#tests)

## Results

### Formation tracking

Return divided by its maximum of 500, as mean ± std over 5 seeds. Each run trains for 2M team steps, and every final
policy is evaluated on the same 100 episodes.

| Learner | N = 1 | N = 2 | N = 3 | N = 5 | Mean over N |
|---|---:|---:|---:|---:|---:|
| iStream-AC | 0.96 ± 0.00 | **0.94 ± 0.01** | **0.93 ± 0.01** | **0.88 ± 0.01** | **0.93 ± 0.00** |
| cStream-AC | 0.96 ± 0.00 | 0.93 ± 0.00 | 0.91 ± 0.01 | 0.87 ± 0.02 | 0.92 ± 0.01 |
| IPPO | 0.95 ± 0.00 | 0.89 ± 0.01 | 0.87 ± 0.01 | 0.82 ± 0.01 | 0.88 ± 0.00 |
| MAPPO | 0.95 ± 0.00 | 0.82 ± 0.18 | 0.89 ± 0.01 | 0.70 ± 0.14 | 0.84 ± 0.08 |
| PID (no learning) | 0.85 | 0.83 | 0.83 | 0.80 | 0.83 |

<p align="center"><img src="docs/media/figures/rl_curves.png" width="820" alt="Evaluation return against team steps per team size"></p>

### Robustness to detection noise and dropout

We add Gaussian noise of standard deviation σ to the detector's box and drop the box with probability *p*.

<table>
<tr>
<td align="center"><img src="docs/media/onboard_clean.png" width="250"><br>clean detection</td>
<td align="center"><img src="docs/media/onboard_noise.png" width="250"><br>noise σ = 0.3 (dotted: true box)</td>
<td align="center"><img src="docs/media/onboard_dropout.png" width="250"><br>dropout</td>
</tr>
</table>

Averaged over 49 combinations of dropout and noise, learners trained on clean detections score only 0.11 to 0.19. A
curriculum that ramps the corruption up to *p* = σ = 0.3 raises this to between 0.41 and 0.48, and both streaming
learners reach 0.48. The return on clean detections falls from about 0.9 to between 0.64 and 0.66.

<p align="center"><img src="docs/media/figures/robustness_curves.png" width="820" alt="Return against dropout, noise and both, trained clean and with the curriculum"></p>

### Continual learning across tasks

One team of three drones learns tracking, waypoint, landing, then tracking again, for 500k steps each, without
resetting its networks. Every learner forgets earlier tasks. cStream-AC has the highest average score, both right
after learning each task (0.72 ± 0.04) and over the three tasks at the end (0.32 ± 0.04).

<table>
<tr>
<td align="center"><img src="docs/media/continual_tracking.gif" width="270"><br>tracking</td>
<td align="center"><img src="docs/media/continual_waypoint.gif" width="270"><br>waypoint</td>
<td align="center"><img src="docs/media/continual_landing.gif" width="270"><br>landing</td>
</tr>
</table>

<sub>Top: iStream-AC, cStream-AC. Bottom: IPPO, MAPPO. All fly the same episode with the policy from the end of that
task's phase (best of 3 seeds), at 1.5× speed.</sub>

<p align="center"><img src="docs/media/figures/continual_sequence.png" width="820" alt="Normalised eval return over the task sequence"></p>

### On-board cost

One team step (act and learn) for three drones on a single CPU thread. The control period is 50 ms. PPO is cheaper on
most steps, but its periodic update blocks one step for 37 to 39 ms.

| Learner | State memory | Rollout buffer | Median step | Worst step | Worst / 50 ms |
|---|---:|---:|---:|---:|---:|
| iStream-AC | 1,107 KiB | none | 1.57 ms | 2.1 ms | 0.04 |
| cStream-AC | 845 KiB | none | 1.37 ms | 1.7 ms | 0.03 |
| MAPPO | 752 KiB | 236 KiB | 0.08 ms | 37.3 ms | 0.75 |
| IPPO | 599 KiB | 236 KiB | 0.08 ms | 39.2 ms | 0.78 |

## Videos

Every learner flies the same episode in the warehouse. The inset is the leader's onboard view, where a green box marks
a detection and a red frame means there is none. Tracking uses seed 1 of the formation-tracking runs. Waypoint and
landing use the best of 3 seeds from the task sequence.

| | iStream-AC | cStream-AC | IPPO | MAPPO |
|---|---|---|---|---|
| Tracking | [mp4](docs/media/videos/tracking_istream_ac.mp4) | [mp4](docs/media/videos/tracking_cstream_ac.mp4) | [mp4](docs/media/videos/tracking_ippo.mp4) | [mp4](docs/media/videos/tracking_mappo.mp4) |
| Waypoint | [mp4](docs/media/videos/waypoint_istream_ac.mp4) | [mp4](docs/media/videos/waypoint_cstream_ac.mp4) | [mp4](docs/media/videos/waypoint_ippo.mp4) | [mp4](docs/media/videos/waypoint_mappo.mp4) |
| Landing | [mp4](docs/media/videos/landing_istream_ac.mp4) | [mp4](docs/media/videos/landing_cstream_ac.mp4) | [mp4](docs/media/videos/landing_ippo.mp4) | [mp4](docs/media/videos/landing_mappo.mp4) |

Animated figures: [learning curves](docs/media/videos/rl_curves.mp4) ·
[task sequence](docs/media/videos/continual_sequence.mp4).

## Experiments

These scripts train, evaluate and plot each experiment, and regenerate the figures, tables and media above:

```sh
uv run python scripts/compare_formation_tracking.py train|eval|plot   # -> runs/
uv run python scripts/compare_dropout_noise.py shift|curriculum         # -> runs_dropout_noise/
bash scripts/run_continual.sh                                           # -> runs_continual/
uv run python scripts/benchmark_onboard.py --out onboard_benchmark.md

uv run python scripts/make_figures.py all            # every figure and table -> runs_plot_fig/
uv run python scripts/make_figures.py tracking -h    # one experiment's outputs and options
uv run python scripts/record_web_media.py   # teaser, onboard views, videos, GIFs -> static/
```

## Environments

The Gymnasium environments are built to transfer to a real drone that flies by onboard vision.

- **Drone:** a velocity-controlled body at a fixed altitude (`flight_altitude`), with a response time of about 0.2 s
  and no attitude dynamics.
- **Action:** `[vx, vy, yaw_rate]` in `[-1, 1]`, in the body frame (x = nose), scaled to 2 m/s and 90 deg/s. This
  matches offboard velocity APIs such as MAVSDK's `VelocityBodyYawspeed` with `down = 0`.
- **Camera:** fixed at the nose, level, 70° FOV.
- **Observation** (`obs_mode`):
  - `"detection"` (default): `[visible, cx, cy, w, h]`, the target's bounding box in YOLO's normalized `xywhn` format,
    or zeros when not detected. `detection_noise` and `detection_dropout` imitate a real detector.
  - `"pixels"`: the camera image, `uint8 (84, 84, 3)` (`image_size`).
  - `"state"`: privileged state, for debugging, scripted controllers and asymmetric critics.

One observation has no motion information, so stack frames (e.g. `gymnasium.wrappers.FrameStackObservation`).

<table>
<tr>
<td align="center"><img src="docs/media/waypoint_onboard.png" width="200"><br>waypoint</td>
<td align="center"><img src="docs/media/landing_onboard.png" width="200"><br>landing</td>
<td align="center"><img src="docs/media/tracking_onboard.png" width="200"><br>tracking</td>
</tr>
</table>

| ID | Task | Detector target |
| -- | ---- | --------------- |
| `DroneWaypoint-v0` | Reach a sequence of waypoints, shown one at a time | green ball |
| `DroneLanding-v0` | Hover 1.2 m from the pad at 0.6 m altitude, facing it, then hand off to the flight controller's own landing (`info["handoff_offset"]`) | orange pad |
| `DroneTracking-v0` | Stay 1.5 m (horizontally) from a wandering person-sized pillar, facing it | red pillar |
| `DroneMorphingTracking-v0` | Tracking, but every 4-8 s the target switches shape and motion (`info` has `shape`, `motion`, `switched`) | red shape |

Landing ends in a hand-off because the level camera loses the pad once the drone is within about 1.4x its height of
it. In waypoint and landing the drone starts facing a random direction, so it has to search first. `info` includes
`target_in_view`, and `is_success` for waypoint and landing.

```python
import gymnasium as gym
import streampilot.env  # registers the environments

env = gym.make("DroneLanding-v0", detection_noise=0.01, detection_dropout=0.05)
obs, info = env.reset(seed=0)  # obs = [visible, cx, cy, w, h]
```

Each task also comes in a warehouse, `DroneWarehouse{Waypoint,Landing,Tracking,MorphingTracking}-v0`
(`warehouse-waypoint` and so on, on the command line). The warehouse is visual only, so a policy trained in one version
runs in the other without changes. These GIFs show scripted controllers, and
`uv run python docs/media/make_gifs.py` regenerates them:

<table>
<tr>
<td align="center"><img src="docs/media/waypoint.gif" width="260"><br><code>DroneWarehouseWaypoint-v0</code></td>
<td align="center"><img src="docs/media/landing.gif" width="260"><br><code>DroneWarehouseLanding-v0</code></td>
<td align="center"><img src="docs/media/tracking.gif" width="260"><br><code>DroneWarehouseTracking-v0</code></td>
</tr>
<tr>
<td align="center"><img src="docs/media/morphing.gif" width="260"><br><code>DroneWarehouseMorphingTracking-v0</code><br>(switching about every 3 s here)</td>
</tr>
</table>

### Formation tasks (multiple drones)

Teams of 2 to 5 drones (`num_drones`, default 3) do the same tasks in formation: a column for two, a triangle for
three, a diamond for four and a wedge for five. Slots are `formation_spacing` (1 m) apart. Drone 0 is the leader, and
the formation points from it to the target.

| ID | Task |
| -- | ---- |
| `DroneFormationWaypoint-v0` | Each stage shows one ball per drone, in the drone's colour. It is complete when every drone is on its ball at the same time |
| `DroneFormationLanding-v0` | The leader lands on the pad and the others on spots behind it. They hand off together, each 1.2 m in front of its spot, with the pad in view (`info["handoff_offset"]`, one row per drone) |
| `DroneFormationTracking-v0` | The leader follows the pillar at 1.5 m, the others hold their slots behind it, and all face the target |
| `DroneFormationWarehouse{Waypoint,Landing,Tracking}-v0` | The same tasks in the warehouse, visual only |
| `DroneFormationFactory-v0` | Tracking in a remanufacturing hall. The team escorts an AGV carrying an end-of-life product around a loop with stops. The product is the detector target, and `products` lets the catalogue drift for continual learning. `info["inspection_coverage"]` measures multi-view inspection |

<table>
<tr>
<td align="center"><img src="docs/media/formation_waypoint.gif" width="260"><br><code>DroneFormationWarehouseWaypoint-v0</code></td>
<td align="center"><img src="docs/media/formation_landing.gif" width="260"><br><code>DroneFormationWarehouseLanding-v0</code></td>
<td align="center"><img src="docs/media/formation_tracking.gif" width="260"><br><code>DroneFormationWarehouseTracking-v0</code></td>
</tr>
</table>

Three drones flown by scripted controllers. The insets are the onboard views, leader on the left, with visible
teammates boxed in magenta.

- **Action:** `(num_drones, 3)`, one body-frame `[vx, vy, yaw_rate]` row per drone.
- **Observation:** one row per drone. In `"detection"` mode a row has the drone's own detection, a one-hot of its slot
  and its teammates' horizontal positions in its body frame, which a real team would share over the radio.
- **Reward:** one team reward, the per-drone terms averaged. The episode ends with a penalty when a drone leaves the
  arena or two drones come within `min_separation` (0.6 m).

```python
env = gym.make("DroneFormationLanding-v0", num_drones=2)
obs, info = env.reset(seed=0)  # obs.shape == (2, 9)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

### Watching the tasks

```sh
uv run streampilot landing                        # scripted controller in the viewer
uv run streampilot tracking --policy random --camera overview
uv run streampilot formation-landing --drones 2
# --policy scripted|pid|mpc|random|zero|CHECKPOINT  --camera chase|overview|onboard|free
# --detection-noise F  --detection-dropout P  --episodes N  --seed S
```

The scripted, PID and MPC controllers read privileged state, so they are references for the tasks, not vision policies.

## Training

All algorithms log to the [Trackio](https://github.com/gradio-app/trackio) project `streampilot`, with one group per
task. `uv run trackio show` opens the dashboard. Logs stay local because training sets `HF_HUB_OFFLINE=1`. Checkpoints
(`latest.pt`, `final.pt`) go to a folder per run in `runs/`. `--help` lists every option.

### Single drone

`streampilot.stream_x` implements Stream AC(λ) from [Elsayed, Vasan & Mahmood (2024),
*Streaming Deep Reinforcement Learning Finally Works*](https://arxiv.org/abs/2410.14606). It stays stable with the ObGD
optimizer (eligibility traces with a bounded step size), sparse initialization, LayerNorm, and online observation and
reward normalization. `streampilot.baselines` has PPO and SAC, based on CleanRL with its default hyperparameters. They
use the same training loop, input features, evaluation and checkpoint format.

```sh
uv run streampilot-train waypoint                     # Stream AC, detection obs, 2M steps
uv run streampilot-train landing --detection-noise 0.01 --detection-dropout 0.05
uv run streampilot-train tracking --obs-mode state --frames 1  # privileged state, for debugging
uv run streampilot-train waypoint --algo ppo          # 2048-step rollouts, 10 epochs of minibatches
uv run streampilot-train waypoint --algo sac          # 1M replay buffer, one update per step
uv run streampilot waypoint --policy runs/waypoint_seed0/final.pt   # watch the result
```

The input is the last `--frames` (default 4) observations plus the previous action. On one core, PPO runs about 1600
steps/s, Stream AC about 700 and SAC about 150.

On the real drone, `Policy` takes raw detector output and applies the same history and the normalization frozen at the
end of training:

```python
from streampilot.policy import Policy

policy = Policy.load("runs/waypoint_seed0/final.pt")
policy.reset()
action = policy(detection)  # [visible, cx, cy, w, h] -> [vx, vy, yaw_rate] in [-1, 1]
```

### Formations with Stream AC

```sh
uv run streampilot-train-formation-stream formation-waypoint                        # iStream-AC, 3 drones, 2M team steps
uv run streampilot-train-formation-stream formation-waypoint --critic centralized   # cStream-AC
uv run streampilot-train-formation-stream formation-landing --drones 2
uv run streampilot formation-landing --policy runs/istream_ac_formation-landing_seed0/final.pt
```

- **iStream-AC:** the drones share no parameters. Each critic sees only its own drone's features, so training is
  decentralised as well as execution. Every learner gets the team reward.
- **cStream-AC:** the critic sees every drone's features and is needed only for training. Each actor keeps its own trace
  and step-size bound.

The drones' networks are updated together as batched weights, which matches separate learners exactly (tests check
this). iStream-AC runs at about 500 team steps/s on one core with 2 or 3 drones. `TeamPolicy` loads the checkpoints.

### Formations with MAPPO and IPPO

```sh
uv run streampilot-train-formation formation-waypoint              # MAPPO, 3 drones, 64 envs, 20M team steps
uv run streampilot-train-formation formation-waypoint --algo ippo
uv run streampilot-train-formation formation-landing --drones 2 --num-envs 128
uv run streampilot formation-landing --policy runs/mappo_formation-landing_seed0/final.pt   # watch it
```

- **Actor:** one policy shared by all drones, each running it on its own features.
- **Critic:** in MAPPO ([Yu et al. 2022](https://arxiv.org/abs/2103.01955)) it sees every drone's features and predicts
  one value for the team. In IPPO (de Witt et al. 2020) it sees one drone's features and predicts that drone's value.
  Both also see privileged state in training unless you pass `--no-critic-state`.

`--num-envs` environments run in `--num-workers` processes. The simulation takes about 90% of the time, so free CPU
cores help more than a GPU. The default install is CPU-only. To update on the GPU, use the CUDA 13.0 build, a multi-GB
download the first time:

```sh
uv run --no-group cpu --group cuda streampilot-train-formation formation-landing
```

A plain `uv run` swaps the CPU build back.

### Task sequence

One team trains on tracking, waypoint, landing, then tracking again. The script compares Stream AC that keeps learning,
frozen after the first task, and trained from scratch on each task, with MAPPO fine-tuned and from scratch.
`--methods ippo` adds IPPO.

```sh
uv run python scripts/compare_continual.py train --steps 1000000 --seeds 1 2 3   # or one run: uv run streampilot-continual --help
uv run python scripts/compare_continual.py report
uv run python scripts/compare_continual.py plot
```

`report` gives success rate, time to complete, accuracy, forward and backward transfer, and steps to recover after a
task change or a swapped drone (`--swap-phase`, Stream AC only).

## Tests

```sh
uv run pytest   # renders offscreen with MUJOCO_GL=egl (set in tests/conftest.py)
```

Rendering the same state can differ by a few intensity levels on a GPU, and the pixel tests allow for that. Detection and
state observations are exactly reproducible.
