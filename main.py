import os
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ============================================================
# Utility Functions
# ============================================================

def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def safe_name(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def nearest_ref_index(pos, trajectory):
    d = trajectory[:, 0:2] - pos.reshape(1, 2)
    return int(np.argmin(np.sum(d * d, axis=1)))


def path_length(path):
    if len(path) < 2:
        return 0.0
    p = np.asarray(path)
    return float(np.sum(np.linalg.norm(np.diff(p[:, 0:2], axis=0), axis=1)))


# ============================================================
# Reference Trajectory
# ============================================================

def generate_reference_trajectory(n=600):
    """
    Smooth reference trajectory.
    The robot should track this path while avoiding 3 obstacles.
    """
    x = np.linspace(0.0, 8.0, n)
    y = 0.45 * x + 0.35 * np.sin(1.35 * x)

    dx = np.gradient(x)
    dy = np.gradient(y)
    theta = np.arctan2(dy, dx)

    return np.vstack([x, y, theta]).T


# ============================================================
# Environment
# ============================================================

class MobileRobotTrackingEnv:
    """
    Unicycle mobile robot.

    State:
        x = [px, py, theta]

    Control:
        u = [v, omega]

    Dynamics:
        px_dot = v cos(theta)
        py_dot = v sin(theta)
        theta_dot = omega
    """

    def __init__(self, dt=0.05):
        self.dt = dt

        self.trajectory = generate_reference_trajectory()

        self.start = np.array([
            self.trajectory[0, 0],
            self.trajectory[0, 1],
            self.trajectory[0, 2],
        ])

        self.goal = self.trajectory[-1, 0:2].copy()

        self.robot_radius = 0.18

        # 3 obstacles, fixed diameter = 0.70 m
        self.obstacle_radius = 0.35
        self.obstacles = np.array([
            [2.20, 0.85],
            [4.35, 2.05],
            [6.25, 2.55],
        ])

        self.v_min = 0.0
        self.v_max = 0.90
        self.w_max = 2.20

        self.max_steps = 520

        self.state = self.start.copy()

    def reset(self):
        self.state = self.start.copy()
        return self.state.copy()

    def clip_control(self, u):
        v = clamp(float(u[0]), self.v_min, self.v_max)
        w = clamp(float(u[1]), -self.w_max, self.w_max)
        return np.array([v, w], dtype=float)

    def step(self, u):
        u = self.clip_control(u)

        x, y, th = self.state
        v, w = u

        x_next = x + v * math.cos(th) * self.dt
        y_next = y + v * math.sin(th) * self.dt
        th_next = wrap_angle(th + w * self.dt)

        self.state = np.array([x_next, y_next, th_next])

        min_margin = self.true_min_safety_margin(self.state)

        collision = min_margin <= 0.0
        goal_dist = float(np.linalg.norm(self.state[0:2] - self.goal))
        success = goal_dist < 0.35

        done = collision or success

        return self.state.copy(), {
            "collision": collision,
            "success": success,
            "goal_dist": goal_dist,
            "min_margin": min_margin,
        }

    def true_min_safety_margin(self, state):
        pos = state[0:2]
        dists = np.linalg.norm(self.obstacles - pos.reshape(1, 2), axis=1)
        margins = dists - (self.robot_radius + self.obstacle_radius)
        return float(np.min(margins))

    def tracking_error(self, state):
        idx = nearest_ref_index(state[0:2], self.trajectory)
        ref = self.trajectory[idx, 0:2]
        return float(np.linalg.norm(state[0:2] - ref))


# ============================================================
# Nominal Controllers
# ============================================================

class GoToGoalController:
    def __init__(self):
        self.name = "Go-to-Goal"

    def compute(self, state, env, step):
        idx = nearest_ref_index(state[0:2], env.trajectory)
        target_idx = min(idx + 20, len(env.trajectory) - 1)
        target = env.trajectory[target_idx, 0:2]

        dx, dy = target - state[0:2]
        rho = math.hypot(dx, dy)
        desired = math.atan2(dy, dx)
        heading_error = wrap_angle(desired - state[2])

        v = 0.80 * rho
        w = 2.4 * heading_error

        return env.clip_control([v, w])


class PurePursuitController:
    def __init__(self):
        self.name = "Pure Pursuit"
        self.lookahead = 0.75

    def compute(self, state, env, step):
        pos = state[0:2]
        idx = nearest_ref_index(pos, env.trajectory)

        target = env.trajectory[-1, 0:2]
        for j in range(idx, len(env.trajectory)):
            if np.linalg.norm(env.trajectory[j, 0:2] - pos) >= self.lookahead:
                target = env.trajectory[j, 0:2]
                break

        dx, dy = target - pos
        angle_to_target = math.atan2(dy, dx)
        alpha = wrap_angle(angle_to_target - state[2])

        v = 0.65
        w = 2.0 * v * math.sin(alpha) / max(self.lookahead, 1e-6)

        if abs(alpha) > 1.2:
            v *= 0.35

        return env.clip_control([v, w])


class PIDTrackingController:
    def __init__(self):
        self.name = "PID Tracking"
        self.prev_heading_error = 0.0
        self.int_heading_error = 0.0

    def compute(self, state, env, step):
        idx = nearest_ref_index(state[0:2], env.trajectory)
        target_idx = min(idx + 18, len(env.trajectory) - 1)
        target = env.trajectory[target_idx, 0:2]

        dx, dy = target - state[0:2]
        rho = math.hypot(dx, dy)
        desired = math.atan2(dy, dx)

        e = wrap_angle(desired - state[2])
        de = wrap_angle(e - self.prev_heading_error) / env.dt
        self.int_heading_error += e * env.dt
        self.prev_heading_error = e

        kp = 2.2
        ki = 0.05
        kd = 0.12

        v = 0.85 * rho
        w = kp * e + ki * self.int_heading_error + kd * de

        if abs(e) > 1.1:
            v *= 0.25

        return env.clip_control([v, w])


class LQRLikeController:
    """
    Lightweight LQR-like tracking law.

    It is not solving Riccati online.
    It uses a local linear error-feedback structure:

        v     = v_ref + kx * ex
        omega = w_ref + ky * ey + kth * etheta

    where errors are expressed in the robot body frame.
    """

    def __init__(self):
        self.name = "LQR-like Tracking"

    def compute(self, state, env, step):
        idx = nearest_ref_index(state[0:2], env.trajectory)
        target_idx = min(idx + 15, len(env.trajectory) - 1)

        ref = env.trajectory[target_idx]
        ref_pos = ref[0:2]
        ref_th = ref[2]

        dx, dy = ref_pos - state[0:2]

        c = math.cos(state[2])
        s = math.sin(state[2])

        # error in robot frame
        ex = c * dx + s * dy
        ey = -s * dx + c * dy
        eth = wrap_angle(ref_th - state[2])

        v_ref = 0.55
        w_ref = 0.0

        kx = 0.9
        ky = 1.8
        kth = 1.2

        v = v_ref + kx * ex
        w = w_ref + ky * ey + kth * eth

        if abs(eth) > 1.2:
            v *= 0.35

        return env.clip_control([v, w])


class MPCLiteController:
    """
    Sampling-based lightweight MPC.

    It predicts short-horizon motion for candidate controls
    and chooses the control with lowest tracking cost.

    This is not a heavy nonlinear MPC solver.
    It is a small real-time style predictive controller.
    """

    def __init__(self):
        self.name = "MPC-Lite"

    def compute(self, state, env, step):
        idx = nearest_ref_index(state[0:2], env.trajectory)

        v_candidates = np.linspace(0.10, env.v_max, 5)
        w_candidates = np.linspace(-env.w_max, env.w_max, 7)

        horizon = 10
        best_cost = 1e18
        best_u = np.array([0.0, 0.0])

        for v in v_candidates:
            for w in w_candidates:
                sim = state.copy()
                cost = 0.0

                for h in range(horizon):
                    sim[0] += v * math.cos(sim[2]) * env.dt
                    sim[1] += v * math.sin(sim[2]) * env.dt
                    sim[2] = wrap_angle(sim[2] + w * env.dt)

                    ref_idx = min(idx + h * 4 + 8, len(env.trajectory) - 1)
                    ref = env.trajectory[ref_idx]

                    pos_err = np.linalg.norm(sim[0:2] - ref[0:2])
                    th_err = abs(wrap_angle(ref[2] - sim[2]))

                    cost += 3.0 * pos_err**2 + 0.3 * th_err**2
                    cost += 0.03 * v**2 + 0.02 * w**2

                if cost < best_cost:
                    best_cost = cost
                    best_u = np.array([v, w])

        return env.clip_control(best_u)


def make_controller(name):
    if name == "Go-to-Goal":
        return GoToGoalController()
    if name == "Pure Pursuit":
        return PurePursuitController()
    if name == "PID Tracking":
        return PIDTrackingController()
    if name == "LQR-like Tracking":
        return LQRLikeController()
    if name == "MPC-Lite":
        return MPCLiteController()

    raise ValueError(name)


# ============================================================
# Faulty LiDAR Sensor Model
# ============================================================

class FaultyLidar:
    """
    Simulated obstacle sensor.

    Fault modes:
        no_fault
        gaussian_noise
        dropout
        sector_dead_false_negative
        delay
        stuck_lidar
    """

    def __init__(self, mode, env, seed=1):
        self.mode = mode
        self.env = env
        self.rng = np.random.default_rng(seed)

        self.scan_range = 3.0
        self.delay_steps = 10
        self.buffer = []

        self.stuck_start = 150
        self.frozen_scan = None

    def _true_relative_scan(self, state):
        pos = state[0:2]
        th = state[2]

        scan = []

        for i, obs in enumerate(self.env.obstacles):
            dx, dy = obs - pos
            r = math.hypot(dx, dy)

            if r <= self.scan_range:
                bearing = wrap_angle(math.atan2(dy, dx) - th)
                scan.append({
                    "id": i,
                    "range": r,
                    "bearing": bearing,
                })

        return scan

    def _scan_to_world_detections(self, state, scan):
        pos = state[0:2]
        th = state[2]

        dets = []
        for m in scan:
            angle = th + m["bearing"]
            x = pos[0] + m["range"] * math.cos(angle)
            y = pos[1] + m["range"] * math.sin(angle)

            dets.append({
                "id": m["id"],
                "center": np.array([x, y], dtype=float),
                "range": float(m["range"]),
                "bearing": float(m["bearing"]),
            })

        return dets

    def sense(self, state, step):
        true_scan = self._true_relative_scan(state)
        true_ids = set([m["id"] for m in true_scan])

        confidence = 1.0
        sensor_age = 0

        if self.mode == "no_fault":
            used_scan = true_scan
            confidence = 1.0

        elif self.mode == "gaussian_noise":
            used_scan = []
            for m in true_scan:
                r = max(0.05, m["range"] + self.rng.normal(0.0, 0.12))
                b = m["bearing"] + self.rng.normal(0.0, 0.07)
                used_scan.append({
                    "id": m["id"],
                    "range": r,
                    "bearing": b,
                })
            confidence = 0.75

        elif self.mode == "dropout":
            if self.rng.random() < 0.30:
                used_scan = []
                confidence = 0.20
            else:
                used_scan = true_scan
                confidence = 0.80

        elif self.mode == "sector_dead_false_negative":
            dead_angle = math.radians(50.0)

            used_scan = []
            for m in true_scan:
                # Front sector is dead, so obstacles in front may be invisible
                if abs(m["bearing"]) < dead_angle:
                    continue
                used_scan.append(m)

            confidence = 0.45

        elif self.mode == "delay":
            self.buffer.append(true_scan)

            if len(self.buffer) <= self.delay_steps:
                used_scan = self.buffer[0]
                sensor_age = len(self.buffer)
            else:
                used_scan = self.buffer[-self.delay_steps]
                sensor_age = self.delay_steps

            confidence = 0.60

        elif self.mode == "stuck_lidar":
            if step < self.stuck_start:
                used_scan = true_scan
                confidence = 0.85
            else:
                if self.frozen_scan is None:
                    self.frozen_scan = true_scan
                used_scan = self.frozen_scan
                confidence = 0.35
                sensor_age = step - self.stuck_start

        else:
            raise ValueError(self.mode)

        dets = self._scan_to_world_detections(state, used_scan)
        detected_ids = set([d["id"] for d in dets])

        if len(true_ids) == 0:
            false_negative_rate = 0.0
        else:
            missed = len(true_ids - detected_ids)
            false_negative_rate = missed / len(true_ids)

        return {
            "detections": dets,
            "confidence": confidence,
            "false_negative_rate": false_negative_rate,
            "sensor_age_steps": sensor_age,
        }


# ============================================================
# Safety Layers
# ============================================================

class NoSafetyLayer:
    def __init__(self):
        self.name = "No Safety"

    def filter(self, u_nom, state, sensor_data, env):
        u_safe = env.clip_control(u_nom)
        intervention = float(np.linalg.norm(u_safe - u_nom))
        return u_safe, intervention


class CBFLikeSafetyLayer:
    """
    Lightweight CBF-inspired safety filter.

    The true continuous CBF condition is:

        h_dot(x,u) + alpha h(x) >= 0

    Here:
        h = distance_to_obstacle - dynamic_safe_distance

    Since this prototype is intended for a lightweight real-time controller,
    the filter uses a practical approximation:

        - inflate safety margin when sensor confidence is low
        - reduce speed near obstacles
        - add turn-away angular velocity
        - reduce maximum speed during sensor faults
    """

    def __init__(self):
        self.name = "CBF-like"

    def filter(self, u_nom, state, sensor_data, env):
        confidence = sensor_data["confidence"]
        dets = sensor_data["detections"]

        v, w = env.clip_control(u_nom)

        # Fault handling:
        # lower confidence -> larger safety margin and lower speed
        margin_inflation = 0.25 + 0.65 * (1.0 - confidence)
        d_safe = env.robot_radius + env.obstacle_radius + margin_inflation

        max_speed_fault = env.v_max * (0.25 + 0.75 * confidence)
        v = min(v, max_speed_fault)

        # If sensor is weak and detects nothing, slow down anyway
        if confidence < 0.40 and len(dets) == 0:
            v = min(v, 0.20)

        pos = state[0:2]
        th = state[2]

        for det in dets:
            obs = det["center"]
            dx, dy = obs - pos
            dist = math.hypot(dx, dy)
            bearing = wrap_angle(math.atan2(dy, dx) - th)

            # h is positive when safe
            h = dist - d_safe

            # approximate closing speed
            closing_speed = v * math.cos(bearing)

            risk_zone = 0.85

            if h < risk_zone and abs(bearing) < math.radians(120.0):
                # Reduce forward speed as obstacle gets closer
                speed_scale = clamp(h / risk_zone, 0.05, 1.0)

                if closing_speed > 0.0:
                    v *= speed_scale

                # Turn away from obstacle
                # obstacle on left -> turn right
                # obstacle on right -> turn left
                turn_sign = -np.sign(math.sin(bearing))
                if turn_sign == 0:
                    turn_sign = 1.0

                turn_strength = clamp((risk_zone - h) / risk_zone, 0.0, 1.0)
                w += turn_sign * env.w_max * 0.85 * turn_strength

        u_safe = env.clip_control([v, w])
        intervention = float(np.linalg.norm(u_safe - env.clip_control(u_nom)))
        return u_safe, intervention


class VOLightweightSafetyLayer:
    """
    Lightweight Velocity-Obstacle-inspired safety filter.

    The idea:
        If current velocity is predicted to move toward an obstacle,
        reduce speed and turn away.

    This is not a full VO solver.
    It is a computationally cheap real-time approximation.
    """

    def __init__(self):
        self.name = "VO-lightweight"

    def filter(self, u_nom, state, sensor_data, env):
        confidence = sensor_data["confidence"]
        dets = sensor_data["detections"]

        v, w = env.clip_control(u_nom)

        # Fault handling
        margin_inflation = 0.20 + 0.55 * (1.0 - confidence)
        d_safe = env.robot_radius + env.obstacle_radius + margin_inflation

        max_speed_fault = env.v_max * (0.30 + 0.70 * confidence)
        v = min(v, max_speed_fault)

        if confidence < 0.40 and len(dets) == 0:
            v = min(v, 0.18)

        pos = state[0:2]
        th = state[2]

        horizon = 2.0

        for det in dets:
            obs = det["center"]
            dx, dy = obs - pos
            dist = math.hypot(dx, dy)
            bearing = wrap_angle(math.atan2(dy, dx) - th)

            forward_component = v * math.cos(bearing)
            lateral_distance = dist * abs(math.sin(bearing))

            if forward_component <= 0.0:
                continue

            time_to_obstacle = dist / max(forward_component, 1e-6)

            in_collision_cone = lateral_distance < d_safe

            if in_collision_cone and time_to_obstacle < horizon:
                severity = clamp((horizon - time_to_obstacle) / horizon, 0.0, 1.0)

                v *= (1.0 - 0.75 * severity)

                turn_sign = -np.sign(math.sin(bearing))
                if turn_sign == 0:
                    turn_sign = 1.0

                w += turn_sign * env.w_max * 0.70 * severity

        u_safe = env.clip_control([v, w])
        intervention = float(np.linalg.norm(u_safe - env.clip_control(u_nom)))
        return u_safe, intervention


def make_safety_layer(name):
    if name == "No Safety":
        return NoSafetyLayer()
    if name == "CBF-like":
        return CBFLikeSafetyLayer()
    if name == "VO-lightweight":
        return VOLightweightSafetyLayer()

    raise ValueError(name)


# ============================================================
# Experiment Runner
# ============================================================

def run_experiment(controller_name, safety_name, fault_mode, seed=0, save_trace=False):
    env = MobileRobotTrackingEnv()
    controller = make_controller(controller_name)
    safety_layer = make_safety_layer(safety_name)
    sensor = FaultyLidar(fault_mode, env, seed=seed)

    state = env.reset()

    path = [state.copy()]
    control_hist = []
    detection_hist = []

    tracking_errors = []
    margins = []
    compute_times = []
    interventions = []
    confidences = []
    false_negatives = []
    sensor_ages = []

    energy_proxy = 0.0
    smoothness = 0.0
    prev_u = np.array([0.0, 0.0])

    collision = False
    success = False

    for k in range(env.max_steps):
        t0 = time.perf_counter()

        u_nom = controller.compute(state, env, k)

        sensor_data = sensor.sense(state, k)

        u_safe, intervention = safety_layer.filter(
            u_nom=u_nom,
            state=state,
            sensor_data=sensor_data,
            env=env,
        )

        compute_ms = (time.perf_counter() - t0) * 1000.0

        next_state, info = env.step(u_safe)

        state = next_state

        path.append(state.copy())
        control_hist.append(u_safe.copy())

        if save_trace:
            detection_hist.append([d["center"].copy() for d in sensor_data["detections"]])

        tr_err = env.tracking_error(state)

        tracking_errors.append(tr_err)
        margins.append(info["min_margin"])
        compute_times.append(compute_ms)
        interventions.append(intervention)
        confidences.append(sensor_data["confidence"])
        false_negatives.append(sensor_data["false_negative_rate"])
        sensor_ages.append(sensor_data["sensor_age_steps"])

        energy_proxy += (u_safe[0] ** 2 + 0.20 * u_safe[1] ** 2) * env.dt
        smoothness += float(np.sum((u_safe - prev_u) ** 2))
        prev_u = u_safe.copy()

        if info["collision"]:
            collision = True
            break

        if info["success"]:
            success = True
            break

    path_arr = np.asarray(path)
    controls_arr = np.asarray(control_hist) if len(control_hist) else np.zeros((0, 2))

    final_distance = float(np.linalg.norm(state[0:2] - env.goal))

    result = {
        "controller": controller_name,
        "safety_layer": safety_name,
        "fault_mode": fault_mode,
        "success": success,
        "collision": collision,
        "timeout": (not success and not collision),
        "steps": len(path_arr) - 1,
        "sim_time_s": (len(path_arr) - 1) * env.dt,
        "final_distance_to_goal": final_distance,
        "path_length": path_length(path_arr),
        "tracking_rmse": float(np.sqrt(np.mean(np.square(tracking_errors)))) if tracking_errors else np.nan,
        "tracking_mean": float(np.mean(tracking_errors)) if tracking_errors else np.nan,
        "min_safety_margin": float(np.min(margins)) if margins else np.nan,
        "energy_proxy": float(energy_proxy),
        "smoothness": float(smoothness),
        "intervention_count": int(np.sum(np.asarray(interventions) > 1e-3)),
        "avg_intervention_norm": float(np.mean(interventions)) if interventions else 0.0,
        "avg_compute_ms": float(np.mean(compute_times)) if compute_times else 0.0,
        "max_compute_ms": float(np.max(compute_times)) if compute_times else 0.0,
        "avg_sensor_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "avg_false_negative_rate": float(np.mean(false_negatives)) if false_negatives else 0.0,
        "avg_sensor_age_steps": float(np.mean(sensor_ages)) if sensor_ages else 0.0,
    }

    trace = None

    if save_trace:
        trace = {
            "env": env,
            "path": path_arr,
            "controls": controls_arr,
            "detections": detection_hist,
            "controller": controller_name,
            "safety_layer": safety_name,
            "fault_mode": fault_mode,
        }

    return result, trace


# ============================================================
# Plotting
# ============================================================

def draw_world(ax, env):
    ax.plot(env.trajectory[:, 0], env.trajectory[:, 1], "k--", linewidth=1.5, label="Reference trajectory")

    for i, obs in enumerate(env.obstacles):
        circ = plt.Circle(
            obs,
            env.obstacle_radius,
            alpha=0.5,
        )
        ax.add_patch(circ)
        ax.text(obs[0], obs[1], f"O{i+1}", ha="center", va="center", fontsize=9)

    ax.plot(env.start[0], env.start[1], "go", markersize=8, label="Start")
    ax.plot(env.goal[0], env.goal[1], "r*", markersize=12, label="Goal")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def plot_trace(trace, output_dir):
    env = trace["env"]
    path = trace["path"]

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_world(ax, env)

    ax.plot(path[:, 0], path[:, 1], linewidth=2.2, label="Robot path")

    ax.set_title(
        f"{trace['controller']} + {trace['safety_layer']} | Fault: {trace['fault_mode']}"
    )
    ax.legend()
    fig.tight_layout()

    fname = f"trajectory_{safe_name(trace['controller'])}_{safe_name(trace['safety_layer'])}_{safe_name(trace['fault_mode'])}.png"
    fig.savefig(os.path.join(output_dir, fname), dpi=300)
    plt.close(fig)


def plot_metric_by_fault(df, metric, output_dir):
    grouped = df.groupby("fault_mode")[metric].mean().sort_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    grouped.plot(kind="bar", ax=ax)

    ax.set_title(f"Average {metric} by Sensor Fault Mode")
    ax.set_ylabel(metric)
    ax.grid(True, axis="y")
    fig.tight_layout()

    fig.savefig(os.path.join(output_dir, f"{metric}_by_fault.png"), dpi=300)
    plt.close(fig)


def plot_metric_by_controller(df, metric, output_dir):
    grouped = df.groupby("controller")[metric].mean().sort_values()

    fig, ax = plt.subplots(figsize=(10, 5))
    grouped.plot(kind="bar", ax=ax)

    ax.set_title(f"Average {metric} by Controller")
    ax.set_ylabel(metric)
    ax.grid(True, axis="y")
    fig.tight_layout()

    fig.savefig(os.path.join(output_dir, f"{metric}_by_controller.png"), dpi=300)
    plt.close(fig)


def plot_controller_safety_heatmap(df, metric, output_dir):
    pivot = df.pivot_table(
        index="controller",
        columns="safety_layer",
        values=metric,
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center")

    ax.set_title(f"{metric}: Controller vs Safety Layer")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(os.path.join(output_dir, f"heatmap_{metric}_controller_safety.png"), dpi=300)
    plt.close(fig)


def create_animation(trace, output_dir):
    env = trace["env"]
    path = trace["path"]
    detections = trace["detections"]

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_world(ax, env)

    robot_path_line, = ax.plot([], [], linewidth=2.0, label="Executed path")
    robot_point, = ax.plot([], [], "bo", markersize=7, label="Robot")
    detection_scatter = ax.scatter([], [], marker="x", s=80, label="LiDAR detections")

    ax.legend(loc="upper left")

    ax.set_title(
        f"Fault-Tolerant Tracking Animation\n"
        f"{trace['controller']} + {trace['safety_layer']} | Fault: {trace['fault_mode']}"
    )

    def update(frame):
        idx = min(frame, len(path) - 1)

        robot_path_line.set_data(path[:idx + 1, 0], path[:idx + 1, 1])
        robot_point.set_data([path[idx, 0]], [path[idx, 1]])

        if idx < len(detections):
            dets = detections[idx]
            if len(dets) > 0:
                arr = np.asarray(dets)
                detection_scatter.set_offsets(arr)
            else:
                detection_scatter.set_offsets(np.empty((0, 2)))

        return robot_path_line, robot_point, detection_scatter

    frames = len(path)
    anim = FuncAnimation(fig, update, frames=frames, interval=70, blit=True)

    fname = "fault_tolerant_safe_tracking_animation.gif"
    anim.save(os.path.join(output_dir, fname), writer=PillowWriter(fps=15))

    plt.close(fig)


# ============================================================
# Main Benchmark
# ============================================================

def main():
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    controllers = [
        "Go-to-Goal",
        "Pure Pursuit",
        "PID Tracking",
        "LQR-like Tracking",
        "MPC-Lite",
    ]

    safety_layers = [
        "No Safety",
        "CBF-like",
        "VO-lightweight",
    ]

    fault_modes = [
        "no_fault",
        "gaussian_noise",
        "dropout",
        "sector_dead_false_negative",
        "delay",
        "stuck_lidar",
    ]

    print("\n============================================================")
    print("Fault-Tolerant Safe Trajectory Tracking Benchmark")
    print("============================================================")
    print(f"Controllers: {len(controllers)}")
    print(f"Safety layers: {len(safety_layers)}")
    print(f"Fault modes: {len(fault_modes)}")
    print(f"Total experiments: {len(controllers) * len(safety_layers) * len(fault_modes)}")
    print("Obstacles: 3 fixed circular obstacles")
    print("Obstacle diameter: 0.70 m")
    print("============================================================\n")

    all_results = []
    traces = {}

    exp_id = 0

    for controller in controllers:
        for safety in safety_layers:
            for fault in fault_modes:
                exp_id += 1

                save_trace = (
                    controller == "MPC-Lite"
                    and safety == "CBF-like"
                )

                print(
                    f"[{exp_id:03d}] Controller={controller:18s} | "
                    f"Safety={safety:14s} | Fault={fault}"
                )

                result, trace = run_experiment(
                    controller_name=controller,
                    safety_name=safety,
                    fault_mode=fault,
                    seed=100 + exp_id,
                    save_trace=save_trace,
                )

                all_results.append(result)

                if trace is not None:
                    traces[fault] = trace

    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(output_dir, "benchmark_summary.csv"), index=False)

    # Summary matrix
    matrix = df.groupby(["controller", "safety_layer"]).agg({
        "success": "mean",
        "collision": "mean",
        "tracking_rmse": "mean",
        "min_safety_margin": "mean",
        "energy_proxy": "mean",
        "avg_compute_ms": "mean",
        "avg_false_negative_rate": "mean",
    }).reset_index()

    matrix.to_csv(os.path.join(output_dir, "controller_safety_matrix.csv"), index=False)

    # Plots
    plot_metric_by_fault(df, "success", output_dir)
    plot_metric_by_fault(df, "collision", output_dir)
    plot_metric_by_fault(df, "tracking_rmse", output_dir)
    plot_metric_by_fault(df, "min_safety_margin", output_dir)
    plot_metric_by_fault(df, "energy_proxy", output_dir)
    plot_metric_by_fault(df, "avg_false_negative_rate", output_dir)

    plot_metric_by_controller(df, "tracking_rmse", output_dir)
    plot_metric_by_controller(df, "energy_proxy", output_dir)
    plot_metric_by_controller(df, "avg_compute_ms", output_dir)

    plot_controller_safety_heatmap(df, "success", output_dir)
    plot_controller_safety_heatmap(df, "collision", output_dir)
    plot_controller_safety_heatmap(df, "tracking_rmse", output_dir)
    plot_controller_safety_heatmap(df, "energy_proxy", output_dir)

    # Selected trajectory plots
    for _, trace in traces.items():
        plot_trace(trace, output_dir)

    # Animation for the hardest fault scenario
    if "sector_dead_false_negative" in traces:
        create_animation(traces["sector_dead_false_negative"], output_dir)
    elif len(traces) > 0:
        create_animation(list(traces.values())[0], output_dir)

    print("\n============================================================")
    print("Saved results")
    print("============================================================")
    print("results/benchmark_summary.csv")
    print("results/controller_safety_matrix.csv")
    print("results/success_by_fault.png")
    print("results/collision_by_fault.png")
    print("results/tracking_rmse_by_fault.png")
    print("results/min_safety_margin_by_fault.png")
    print("results/energy_proxy_by_fault.png")
    print("results/avg_false_negative_rate_by_fault.png")
    print("results/heatmap_success_controller_safety.png")
    print("results/heatmap_collision_controller_safety.png")
    print("results/heatmap_tracking_rmse_controller_safety.png")
    print("results/fault_tolerant_safe_tracking_animation.gif")
    print("============================================================\n")

    print("\nTop 10 runs by success, collision, tracking RMSE:")
    ranking = df.sort_values(
        by=["success", "collision", "tracking_rmse"],
        ascending=[False, True, True],
    ).head(10)

    print(ranking[[
        "controller",
        "safety_layer",
        "fault_mode",
        "success",
        "collision",
        "tracking_rmse",
        "min_safety_margin",
        "energy_proxy",
        "avg_compute_ms",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
