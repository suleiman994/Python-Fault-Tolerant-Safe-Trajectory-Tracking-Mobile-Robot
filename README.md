# Python Fault-Tolerant Safe Trajectory Tracking for Mobile Robots

This project implements an early prototype for fault-tolerant safe trajectory tracking of a mobile robot under degraded LiDAR sensing.

The main goal is to study how different trajectory-tracking controllers behave when combined with lightweight safety layers under several LiDAR fault modes.

The project investigates the following question:

```text
Can a mobile robot safely track a desired trajectory when obstacle information is incomplete, delayed, noisy, or partially missing?
```

The answer from this first prototype is important:

```text
Tracking control alone is not safe.
A safety layer can reduce collisions.
However, safety filtering alone is not enough when the reference trajectory itself is infeasible.
```

This project is the first diagnostic step toward a larger research architecture involving global planning, local replanning, CLF-CBF safety, nonlinear MPC, obstacle memory, and fault-tolerant sensing.

---

## 1. Project Motivation

A mobile robot is often required to follow a reference trajectory while avoiding obstacles.

In real systems, the robot may not always receive perfect sensor information.

LiDAR can suffer from:

```text
dropout
measurement noise
dead sectors
delay
stuck readings
temporary blackout
false negatives
```

If the robot follows a trajectory blindly, it may collide with obstacles.

If the robot becomes too conservative, it may stop and never reach the goal.

Therefore, this project studies the interaction between:

```text
nominal tracking controllers
safety layers
sensor confidence
faulty LiDAR measurements
trajectory feasibility
```

---

## 2. System Architecture

The implemented architecture is:

```text
Reference trajectory
        ↓
Nominal tracking controller
        ↓
Faulty LiDAR sensor model
        ↓
Sensor confidence estimation
        ↓
Safety layer
        ↓
Safe control command
        ↓
Unicycle mobile robot
        ↓
Metrics, plots, heatmaps, and animation
```

The robot receives a nominal tracking command:

```text
u_nom = [v, omega]
```

where:

```text
v     = linear velocity
omega = angular velocity
```

The safety layer modifies this command when obstacles or sensor faults are detected:

```text
u_safe = safety_filter(u_nom, sensor_confidence, obstacle_detections)
```

---

## 3. Mobile Robot Model

The robot is modeled using the unicycle kinematic model.

The continuous-time dynamics are:

```text
x_dot     = v cos(theta)
y_dot     = v sin(theta)
theta_dot = omega
```

where:

```text
x, y  = robot position
theta = robot heading angle
v     = linear velocity
omega = angular velocity
```

The discrete-time model used in simulation is:

```text
x(k+1)     = x(k) + v(k) cos(theta(k)) dt
y(k+1)     = y(k) + v(k) sin(theta(k)) dt
theta(k+1) = theta(k) + omega(k) dt
```

This model is simple, lightweight, and suitable for real-time mobile robot control studies.

---

## 4. Reference Trajectory

In this first prototype, the reference trajectory is generated mathematically as a smooth curve.

The trajectory is not produced by a global planner.

This is intentional because the prototype is used to test what happens when the reference trajectory may pass close to obstacles.

The trajectory is represented as:

```text
x_ref(t), y_ref(t), theta_ref(t)
```

The tracking controllers attempt to follow this trajectory while the safety layer tries to prevent collision.

One major result of this project is that:

```text
If the reference trajectory itself is unsafe, a safety layer may prevent collision but cannot guarantee task completion.
```

This motivates later projects that add an A* global planner and local replanning.

---

## 5. Obstacles

The environment contains three fixed circular obstacles.

Each obstacle has a fixed radius.

The robot must track the trajectory while avoiding these obstacles.

The safety margin is computed as:

```text
safety_margin = distance_to_obstacle - (robot_radius + obstacle_radius)
```

Interpretation:

```text
safety_margin > 0  means the robot is outside the obstacle
safety_margin = 0  means contact
safety_margin < 0  means collision or overlap
```

The metric `min_safety_margin` is used to evaluate how close the robot gets to obstacles.

---

## 6. Nominal Controllers

Five nominal trajectory-tracking controllers are tested.

### 6.1 Go-to-Goal Controller

The Go-to-Goal controller drives the robot toward a target point ahead on the reference trajectory.

It uses:

```text
distance error
heading error
```

The controller is simple and fast, but it can cut corners and does not reason about obstacles.

---

### 6.2 Pure Pursuit Controller

Pure Pursuit selects a lookahead point on the trajectory and steers the robot toward it.

The concept is:

```text
choose a point ahead on the path
turn toward that point
move forward
```

Pure Pursuit is widely used in mobile robotics and autonomous vehicles.

It is smooth and intuitive, but it can fail when the path passes too close to obstacles.

---

### 6.3 PID Tracking Controller

The PID controller regulates heading error using proportional, integral, and derivative terms.

The general idea is:

```text
omega = Kp e + Ki integral(e) + Kd derivative(e)
```

where:

```text
e = heading error
```

PID is simple and lightweight, but it does not explicitly handle obstacle constraints.

---

### 6.4 LQR-like Tracking Controller

The LQR-like controller uses a local error-feedback structure.

The error is expressed in the robot body frame:

```text
e_x = longitudinal error
e_y = lateral error
e_theta = heading error
```

The control has the form:

```text
v     = v_ref + kx e_x
omega = ky e_y + ktheta e_theta
```

This resembles an LQR-style state-feedback controller, but it is implemented as a lightweight local tracking law rather than a full Riccati-based controller.

---

### 6.5 MPC-Lite Controller

The MPC-Lite controller predicts short future motion for several candidate velocity commands.

It chooses the control input with the lowest predicted tracking cost.

This is a lightweight predictive controller, not a full nonlinear MPC optimizer.

Its purpose in this prototype is to compare predictive tracking behavior against simpler controllers.

---

## 7. Safety Layers

Three safety configurations are tested.

---

### 7.1 No Safety

In this case, the nominal controller command is sent directly to the robot:

```text
u_safe = u_nom
```

This tests whether trajectory tracking alone is sufficient.

The results show that tracking alone is not safe when the reference trajectory passes close to obstacles.

---

### 7.2 CBF-like Safety Filter

The CBF-like safety filter is inspired by Control Barrier Functions.

A safety function is defined as:

```text
h(x) = distance_to_obstacle - dynamic_safe_distance
```

The robot is safe when:

```text
h(x) > 0
```

The safety filter modifies the nominal control command by:

```text
increasing the safety margin when sensor confidence is low
reducing forward speed near obstacles
turning away from nearby obstacles
slowing down during LiDAR degradation
```

This is not a full optimization-based CBF-QP yet.

It is a lightweight CBF-inspired safety rule suitable for early real-time prototyping.

---

### 7.3 Velocity-Obstacle Lightweight Layer

The Velocity-Obstacle lightweight layer predicts whether the current velocity will move the robot toward an obstacle.

If a collision risk is detected, it:

```text
reduces forward velocity
adds angular velocity away from the obstacle
```

This layer is reactive and computationally cheap.

However, in this prototype, it was not strong enough to reliably prevent collisions.

---

## 8. Faulty LiDAR Sensor Model

The project simulates several LiDAR fault modes.

### Fault cases used in this prototype

```text
1. no_fault
2. gaussian_noise
3. dropout
4. sector_dead_false_negative
5. delay
6. stuck_lidar
```

---

### 8.1 no_fault

The LiDAR returns correct obstacle measurements.

This is the baseline sensing case.

---

### 8.2 gaussian_noise

Gaussian noise is added to range and bearing measurements.

This simulates normal sensor uncertainty.

---

### 8.3 dropout

The LiDAR randomly loses measurements.

This simulates temporary missing data.

---

### 8.4 sector_dead_false_negative

A front sector of the LiDAR becomes blind.

Obstacles in that sector may not be detected.

This is one of the most dangerous cases because the robot may believe the path is clear.

---

### 8.5 delay

The LiDAR returns old measurements.

The robot reacts to outdated obstacle positions.

---

### 8.6 stuck_lidar

The LiDAR reading becomes frozen after a certain time.

The robot keeps receiving stale information.

---

## 9. Sensor Confidence

Each LiDAR fault mode is assigned a confidence level.

The confidence value is:

```text
c = 1.0  healthy sensor
c < 1.0 degraded sensor
```

The safety layer uses this confidence to modify the robot behavior.

For example:

```text
low confidence → larger safety margin
low confidence → lower maximum speed
low confidence → more conservative behavior
```

A simple adaptive safety distance is:

```text
d_safe = d_0 + k(1 - c)
```

where:

```text
d_0 = nominal safety distance
k   = inflation gain
c   = sensor confidence
```

This means that when the LiDAR becomes less reliable, the robot increases its safety margin.

---

## 10. Metrics

The project computes several metrics for each controller, safety layer, and fault mode.

### success

Indicates whether the robot reached the goal.

```text
success = 1 means the robot reached the goal
success = 0 means it did not reach the goal
```

---

### collision

Indicates whether the robot collided with an obstacle.

```text
collision = 1 means collision occurred
collision = 0 means no collision occurred
```

---

### timeout

Indicates whether the robot avoided collision but failed to reach the goal within the maximum number of steps.

This often means:

```text
safe but stuck
```

---

### tracking_rmse

Root-mean-square tracking error between the robot path and the reference trajectory.

Low tracking error is good only if there is no collision.

A robot can track the path very accurately and still collide if the path itself is unsafe.

---

### min_safety_margin

The minimum distance margin to obstacles.

```text
positive margin = safe separation
negative margin = collision or overlap
```

---

### energy_proxy

A simple proxy for control effort:

```text
energy_proxy = sum(v^2 + 0.2 omega^2) dt
```

This is not exact electrical energy, but it is useful for comparing aggressive versus smooth control behavior.

---

### avg_compute_ms

Average computation time per control loop.

This is important for real-time and microcontroller feasibility.

---

### avg_false_negative_rate

Average rate of missed obstacle detections.

This is important for evaluating sensor degradation.

---

## 11. Experimental Design

The benchmark compares:

```text
5 nominal controllers
×
3 safety configurations
×
6 LiDAR fault modes
=
90 experiments
```

The tested nominal controllers are:

```text
Go-to-Goal
Pure Pursuit
PID Tracking
LQR-like Tracking
MPC-Lite
```

The tested safety configurations are:

```text
No Safety
CBF-like
VO-lightweight
```

The tested LiDAR modes are:

```text
no_fault
gaussian_noise
dropout
sector_dead_false_negative
delay
stuck_lidar
```

---

## 12. Main Results

The first important result is:

```text
No Safety produced collision in almost all controller cases.
```

This means that trajectory tracking alone is not safe.

The second important result is:

```text
CBF-like reduced collision rates compared with No Safety.
```

For example, in the aggregate controller-safety matrix:

```text
LQR-like Tracking + No Safety:
collision = 1.00

LQR-like Tracking + CBF-like:
collision ≈ 0.17
```

and:

```text
Pure Pursuit + No Safety:
collision = 1.00

Pure Pursuit + CBF-like:
collision ≈ 0.17
```

This shows that the CBF-like safety layer significantly improved safety.

However, the third important result is:

```text
success remained low because the robot often became safe but stuck.
```

This happened because the reference trajectory itself was not globally planned around the obstacles.

The safety layer could slow down, stop, or turn away, but it could not generate a complete alternative path.

---

## 13. Interpretation of the Heatmaps

The project generates heatmaps for:

```text
success
collision
tracking_rmse
min_safety_margin
energy_proxy
avg_compute_ms
```

---

### Collision heatmap

The collision heatmap shows how often each controller-safety pair collided.

Main interpretation:

```text
No Safety has high collision rates.
VO-lightweight also has high collision rates in this prototype.
CBF-like has lower collision rates.
```

This proves that the CBF-like safety layer is useful for reducing collisions.

---

### Success heatmap

The success heatmap shows whether the robot reached the goal.

In this prototype, success remains low.

This means that safety alone is not enough.

The robot needs a global planner or a local replanner to find a feasible path around obstacles.

---

### Tracking RMSE heatmap

The tracking error can be misleading.

Some No Safety cases have very low tracking error because the robot follows the reference trajectory closely.

However, if the reference trajectory passes through or near obstacles, good tracking can still lead to collision.

Therefore:

```text
low tracking error does not imply safe navigation
```

---

### Min safety margin heatmap

Positive margins indicate safer behavior.

CBF-like generally improves safety margins compared with No Safety.

---

### Computation time heatmap

The lightweight safety layers are fast.

This is important because the final research direction targets real-time implementation and possibly microcontroller-level control.

---

## 14. Key Scientific Finding

The central finding of this prototype is:

```text
A safety filter can reduce collisions, but it cannot replace trajectory planning.
```

In other words:

```text
Tracking controller ≠ planner
Safety layer ≠ planner
```

If the reference trajectory is infeasible or unsafe, the robot needs:

```text
global planning
local replanning
or both
```

This directly motivated the next project, where an A* global planner was added.

---

## 15. Limitations of This Prototype

This prototype is intentionally simple and diagnostic.

The main limitations are:

```text
the reference trajectory is generated mathematically, not by a global planner
the CBF layer is rule-based, not a full QP-based CBF
the VO layer is lightweight and reactive
the robot has no obstacle memory
there is no local A* replanner
there is no unknown obstacle scenario yet
```

These limitations are not mistakes.

They are research steps that explain why later versions add:

```text
A* global planning
CLF-CBF-QP
Nonlinear MPC
unknown obstacles
obstacle memory
local A* replanning
```

---

## 16. Generated Files

The project generates the following files inside the `results/` folder.

### Main CSV files

```text
results/benchmark_summary.csv
results/controller_safety_matrix.csv
```

### Fault-mode plots

```text
results/success_by_fault.png
results/collision_by_fault.png
results/tracking_rmse_by_fault.png
results/min_safety_margin_by_fault.png
results/energy_proxy_by_fault.png
results/avg_false_negative_rate_by_fault.png
```

### Controller plots

```text
results/tracking_rmse_by_controller.png
results/energy_proxy_by_controller.png
results/avg_compute_ms_by_controller.png
```

### Heatmaps

```text
results/heatmap_success_controller_safety.png
results/heatmap_collision_controller_safety.png
results/heatmap_tracking_rmse_controller_safety.png
results/heatmap_energy_proxy_controller_safety.png
```

### Trajectory plots

```text
results/trajectory_<controller>_<safety>_<fault>.png
```

### Animation

```text
results/fault_tolerant_safe_tracking_animation.gif
```

The animation shows the robot motion, reference trajectory, obstacles, and detected LiDAR obstacle points.

---

## 17. How to Run

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the benchmark:

```bash
python main.py
```

Open the main results:

```bash
xdg-open results/benchmark_summary.csv
xdg-open results/controller_safety_matrix.csv
```

Open the heatmaps:

```bash
xdg-open results/heatmap_collision_controller_safety.png
xdg-open results/heatmap_success_controller_safety.png
xdg-open results/heatmap_tracking_rmse_controller_safety.png
```

Open the animation:

```bash
xdg-open results/fault_tolerant_safe_tracking_animation.gif
```

---

## 18. Project Structure

```text
python-fault-tolerant-safe-trajectory-tracking-mobile-robot/
│
├── main.py
├── requirements.txt
├── README.md
│
└── results/
    ├── benchmark_summary.csv
    ├── controller_safety_matrix.csv
    ├── success_by_fault.png
    ├── collision_by_fault.png
    ├── tracking_rmse_by_fault.png
    ├── min_safety_margin_by_fault.png
    ├── energy_proxy_by_fault.png
    ├── avg_false_negative_rate_by_fault.png
    ├── heatmap_success_controller_safety.png
    ├── heatmap_collision_controller_safety.png
    ├── heatmap_tracking_rmse_controller_safety.png
    ├── heatmap_energy_proxy_controller_safety.png
    ├── trajectory_*.png
    └── fault_tolerant_safe_tracking_animation.gif
```

---

## 19. Conclusion

This project demonstrates an important principle in safe mobile robot navigation:

```text
A nominal trajectory-tracking controller can follow a path, but it does not guarantee safety.
A safety layer can reduce collision risk, but it does not guarantee task completion if the reference path is infeasible.
```

The best safety behavior in this prototype was obtained using the CBF-like safety filter, which reduced collisions compared with No Safety.

However, the low success rate shows that safe tracking requires more than a reactive safety filter.

The next research step is to add a global planner, so the reference trajectory is feasible before tracking begins.

This motivates the next project:

```text
Python-Global-Planner-Fault-Tolerant-CLF-CBF-Safe-Tracking
```

where A* global planning is introduced.

---

## Author

sueliman Diabat

---

## Visual Results

### Collision Heatmap

The collision heatmap compares the collision rate for each controller and safety-layer combination.

![Collision Heatmap](results/heatmap_collision_controller_safety.png)

---

### Success Heatmap

The success heatmap shows whether the robot was able to reach the goal under different controller and safety-layer combinations.

![Success Heatmap](results/heatmap_success_controller_safety.png)

---

### Tracking RMSE Heatmap

This heatmap shows the trajectory tracking error. A lower value means better tracking, but low tracking error alone does not guarantee safety.

![Tracking RMSE Heatmap](results/heatmap_tracking_rmse_controller_safety.png)

---

### Energy Proxy Heatmap

This heatmap compares the approximate control effort for different methods.

![Energy Proxy Heatmap](results/heatmap_energy_proxy_controller_safety.png)

---

### Collision by LiDAR Fault Mode

This plot shows how different LiDAR faults affect the collision rate.

![Collision by Fault Mode](results/collision_by_fault.png)

---

### Success by LiDAR Fault Mode

This plot shows the success rate under different LiDAR degradation cases.

![Success by Fault Mode](results/success_by_fault.png)

---

### Minimum Safety Margin by Fault Mode

This plot shows the closest distance margin between the robot and obstacles under different sensor faults.

![Minimum Safety Margin](results/min_safety_margin_by_fault.png)

---

### Example Executed Trajectory

Example trajectory using MPC-Lite with the CBF-like safety layer under LiDAR delay.

![Example Trajectory](results/trajectory_mpc_lite_cbf_like_delay.png)

---

### Animation

The animation shows the robot tracking the reference trajectory while reacting to obstacles and faulty LiDAR measurements.

![Fault-Tolerant Safe Tracking Animation](results/fault_tolerant_safe_tracking_animation.gif)

