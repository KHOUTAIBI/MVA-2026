# Robotics with Pinocchio and MuJoCo

Seven notebooks from the MVA robotics course at ENS Paris-Saclay, 2025–26. The animation follows six experiments in kinematics, optimal control, reinforcement learning and contact dynamics.

![UR5 motion, TIAGo frame Jacobians, PPO with direct and filtered feedback, TIAGo reaching, cart-pole LQR and a falling cube](pinocchio.webp)

## Experiments in the animation

- **UR5 minimum-time control.** The arm moves between two configurations in **1.206 s**. CasADi and IPOPT solve a 50-interval optimal control problem with bounds on joint positions, velocities, accelerations and torques. Orange segments mark joints at the 20 N·m limit. The solver starts from a trajectory computed without torque bounds and stretched to three times its duration.
- **TIAGo frame Jacobians.** The shoulder turns at 0.65 rad/s. The amber arrow shows the velocity of the tool origin. The bars show its components along the rotating tool axes (`LOCAL`) and fixed world axes (`LOCAL_WORLD_ALIGNED`). The replay also checks the `WORLD` twist, whose linear part refers to the world origin. The tool velocity agrees with centred finite differences to within 10⁻⁹ m/s.
- **PPO with delayed feedback.** The same policy starts from a 0.15 rad tilt in both trials. It balances for **1,000 steps** with direct feedback. With a 0.2 s low-pass filter on both observations and actions, the episode ends at **step 12**. The animation shows the first 50 steps and holds the last pose of the shorter run. The labels give total episode lengths for this pair of trials.
- **TIAGo inverse kinematics.** The task specifies both position and orientation. At each step, the pseudoinverse of the tool Jacobian maps the pose error to a velocity update. The graph shows the translational error, which falls from **516 mm to 3.7 mm** in 500 updates. The schematic links follow the robot’s computed frame poses.
- **Cart-pole feedback.** A linear quadratic regulator (LQR) designed at the upright equilibrium controls the nonlinear simulator. Starting at a 0.1 rad tilt, the cart travels 39.6 cm from the origin and returns to within 6 mm after 10 s.
- **Frictional contact.** A 20 cm cube drops onto a plane with a friction coefficient of 0.5. A projected Gauss–Seidel solver computes the contact impulses at 1 ms intervals. The graph tracks the centre height over **one second**. Amber dots mark corners within the contact margin.

## Notebooks

| Practical | Experiment |
|---|---|
| [UR5 and obstacles](01_ur5_obstacles.ipynb) | Compare random search with constrained optimisation in configuration space. |
| [TIAGo Jacobians and inverse kinematics](02_tiago_inverse_kinematics.ipynb) | Compare local, world and world-aligned Jacobians and steer a mobile manipulator towards a target pose. |
| [Contact dynamics](03_contact_dynamics.ipynb) | Simulate falling and sliding cubes and compare contact solvers. |
| [Cart-pole control](04_cartpole.ipynb) | Linearise the dynamics around the upright position and design a feedback controller with LQR. |
| [UR5 minimum-time control](05_ur5_minimum_time.ipynb) | Minimise travel time and study how the initial guess affects the torque-constrained solution. |
| [Planar robot geometry](06_planar_geometry.ipynb) | Solve inverse geometry problems with penalty functions and explicit constraints. |
| [PPO for an inverted pendulum](07_ppo_pendulum.ipynb) | Compare PID and PPO, filter actions and observations, and train with a history of ten observations. |

## PPO training runs

![Training returns with direct feedback, filtering and a history of ten observations](ppo_training.png)

The [original TensorBoard measurements](training.csv) show the running mean episode return. Training stopped at different times. The history experiment also applied the filter twice, so these runs cannot isolate the effect of memory. The [adapted notebook](07_ppo_pendulum.ipynb) uses a single filter in both delayed variants and resets its state at the start of each episode.

The animation uses a fresh PPO policy trained for 28,672 steps with seed 42 on Gymnasium’s MuJoCo `InvertedPendulum-v4`. It uses deterministic actions in both trials. The original saved policies came from interrupted runs.

## Reproduce the six experiments

Run these commands from the `Robotics` directory.

```bash
conda env create -f environment.yml
conda activate mva-robotics
python replay.py
```

[The replay script](replay.py) runs selected notebook cells without opening Meshcat. It prints the measurements and writes the trajectories to `robotics_results.npz` in the current directory. The animation plays each trajectory at a different speed. The trajectory plots use simulation time or iteration count.

Run `python pendulum.py` for the PPO comparison alone. It uses [the saved actor weights](ppo_28672.npz). To retrain and overwrite those weights, run `python pendulum.py --train`.

For the full exercises, run `jupyter lab` in the same environment. The first six notebooks retain their original plots. The seventh covers the MuJoCo exercises through Question 4 of TP4 and omits the unfinished Upkie bonus. Its training budget is adjustable with `TRAIN_STEPS`. The optional cold-start trial in the UR5 notebook can fail to converge.

## Credits

Course notebooks, diagrams and helper modules adapted from the [2025 MVA robotics exercises](https://github.com/ajsat/2025_mva_robotics_exercises/tree/c5fad0ef1d134a032830a2546ce93d5e82c32532) under the [BSD 3-Clause licence](LICENSE). Robot models come from [example-robot-data](https://github.com/Gepetto/example-robot-data). Coursework, replay and figures by Iliass Khoutaibi.
