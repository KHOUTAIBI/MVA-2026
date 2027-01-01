"""Reproduce the six robotics experiments without a Meshcat server.

This script executes specific code cells from the local notebooks in this folder.
"""
import json
from pathlib import Path

import casadi as cs
import numpy as np
import pinocchio as pin
import pinocchio.casadi as cpin

from pendulum import compare
from tp1.tiago_loader import loadTiago
from tp2.contact_dyn import create_cubes, computeContactProblem
from utils.load_ur5_with_obstacles import load_ur5


def run_cells(filename, indices, **inputs):
    cells = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    cells = json.loads(cells)["cells"]
    scope = dict(np=np, pin=pin, cs=cs, cpin=cpin, **inputs)
    for i in indices:
        code = "".join(line for line in cells[i]["source"]
                       if not line.strip().startswith(("viz.", "time.sleep")))
        exec(compile(code, f"{filename} cell {i}", "exec"), scope)
    return scope


def tiago_frames(model, tool):
    return [model.getFrameId(name) for name in
              ["base_link", "torso_lift_link", "head_2_link"] +
              [f"arm_{i}_link" for i in range(1, 8)]] + [tool]


def reach():
    robot = loadTiago()
    run = run_cells("02_tiago_inverse_kinematics.ipynb", [14, 42, 44], robot=robot)
    goal, q, tool = run["oMgoal"], run["q0"], run["IDX_TOOL"]
    model, data = robot.model, robot.data
    # TP1, cell 55. Record every tenth iterate and the position error in metres.
    frames = tiago_frames(model, tool)
    poses, errors = [], []
    for k in range(501):
        pin.framesForwardKinematics(model, data, q)
        delta = data.oMf[tool].actInv(goal)
        if k % 10 == 0:
            poses.append([data.oMf[i].homogeneous.copy() for i in frames])
            errors.append(np.linalg.norm(delta.translation))
        if k < 500:
            J = pin.computeFrameJacobian(model, data, q, tool, pin.LOCAL)
            v = np.linalg.pinv(J) @ pin.log(delta).vector
            q = pin.integrate(model, q, run["DT"] * v)
    print(f"TIAGo position error: {errors[0]:.6f} to {errors[-1]:.6f} m")
    return dict(poses=np.array(poses), error=errors, goal=goal.translation)


def jacobians():
    """TP1 frame conventions evaluated along a constant-speed shoulder sweep."""
    robot = loadTiago()
    run = run_cells("02_tiago_inverse_kinematics.ipynb", [14, 44], robot=robot)
    model, data, tool = robot.model, robot.data, run["IDX_TOOL"]
    frames = tiago_frames(model, tool)
    q = run["q0"].copy()
    q[model.joints[model.getJointId("arm_1_joint")].idx_q] = .7
    velocity = np.zeros(model.nv)
    velocity[model.joints[model.getJointId("arm_1_joint")].idx_v] = .65
    poses, twists, residuals = [], [], []
    for t in np.linspace(0, 2, 51):
        qt = pin.integrate(model, q, t * velocity)
        pin.framesForwardKinematics(model, data, qt)
        poses.append([data.oMf[i].homogeneous.copy() for i in frames])
        placement = data.oMf[tool].copy()
        local, aligned, world = [pin.computeFrameJacobian(model, data, qt, tool, ref) @ velocity
                                 for ref in (pin.LOCAL, pin.LOCAL_WORLD_ALIGNED, pin.WORLD)]
        np.testing.assert_allclose(placement.action @ local, world, atol=1e-10)
        np.testing.assert_allclose(placement.rotation @ local[:3], aligned[:3], atol=1e-10)
        twists.append([local, aligned, world])
        # Independently check the tool origin velocity by centred differences.
        points = []
        for h in [-1e-5, 1e-5]:
            pin.framesForwardKinematics(model, data, pin.integrate(model, qt, h * velocity))
            points.append(data.oMf[tool].translation.copy())
        residuals.append(np.linalg.norm((points[1] - points[0]) / 2e-5 - aligned[:3]))
    print(f"TIAGo maximum velocity discrepancy: {max(residuals):.2e} m/s")
    return dict(sweep=poses, twists=twists)


def cartpole():
    # TP3, part 1. Compute the steady-state gain once for the fixed linearisation.
    from scipy.linalg import solve_discrete_are
    run = run_cells("04_cartpole.ipynb", [11, 14, 17])
    A, B = run["A"], run["B"]
    P = solve_discrete_are(A, B, np.eye(4), np.eye(1))
    K = np.linalg.solve(np.eye(1) + B.T @ P @ B, B.T @ P @ A)
    states = [np.array([0., 0., .1, 0.])]
    for _ in range(1000):
        x = states[-1]
        states.append(run["nls_cartpole"](x, -(K @ x).item(), run["Ts"]))
    print(f"LQR final state norm: {np.linalg.norm(states[-1]):.6f}")
    return dict(lqr=np.array(states), lqr_dt=run["Ts"])


def contact():
    run = run_cells("03_contact_dynamics.ipynb", [7, 10, 12], create_cubes=create_cubes,
                    computeContactProblem=computeContactProblem)
    q = np.array(run["qs"])
    print(f"Cube centre height: {q[0,2]:.4f} to {q[-1,2]:.4f} m")
    return dict(cube=q, dt=run["dt"], side=run["cube_dimension"])


def minimum_time():
    robot = load_ur5()
    np.random.seed(0)
    run = run_cells("05_ur5_minimum_time.ipynb", [5, 6, 8], robot=robot)
    opt = run["opti"]
    opt.solver("ipopt", {"expand": True, "print_time": False}, {"print_level": 0})
    first = opt.solve()
    updates = run_cells("05_ur5_minimum_time.ipynb", [14], robot=robot, opti=opt,
                        **{k: run[k] for k in ("N", "q_traj", "qdot_traj", "qddot_control")})
    # Stretch the acceleration-only solution by 3 before imposing the torque bounds.
    for name, scale in (("q_traj", 1), ("qdot_traj", 1/3), ("qddot_control", 1/9), ("dt", 3)):
        opt.set_initial(run[name], first.value(run[name]) * scale)
    sol = opt.solve()
    tau = sol.value(cs.hcat(updates["tau_traj"]))
    duration = sol.value(run["dt"]) * run["N"]
    print(f"UR5 duration: {duration:.6f} s, peak torque: {np.abs(tau).max():.4f} N m")
    return dict(q=sol.value(run["q_traj"]), torque=tau, duration=duration)


if __name__ == "__main__":
    np.savez_compressed("robotics_results.npz", **reach(), **contact(), **minimum_time(),
                        **jacobians(), **cartpole(), **compare())
