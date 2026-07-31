# Stage 1 Completed – Environment Development

## Overview

A custom simulation environment was developed using PyBullet to simulate a physics-based ball navigation task. The objective is to move a ball from a random starting position to a randomly generated target location within a bounded arena.

---

## Implemented Features

- 3D plane environment
- Physics-based ball movement
- Random start position generation
- Random target generation
- Arena boundary constraints
- Distance-based reward function
- Episode termination conditions
- Visual target marker
- Expert PD controller

---

## State Representation

The environment state consists of six variables:

| Variable | Description |
|-----------|-------------|
| Ball X Position | Current X coordinate of the ball |
| Ball Y Position | Current Y coordinate of the ball |
| Ball X Velocity | Velocity along the X axis |
| Ball Y Velocity | Velocity along the Y axis |
| Target X Position | Target X coordinate |
| Target Y Position | Target Y coordinate |

State Vector:

```python
[
    ball_x,
    ball_y,
    velocity_x,
    velocity_y,
    target_x,
    target_y
]
```

---

## Action Representation

The agent controls the ball by applying forces in two directions.

Action Vector:

```python
[
    force_x,
    force_y
]
```

Where:

- `force_x` controls movement along the X axis
- `force_y` controls movement along the Y axis

---

## Reward Function

The reward is based on the change in distance to the target.

### Positive Reward

The agent receives a positive reward when moving closer to the target.

### Negative Reward

The agent receives a negative reward when moving away from the target.

### Success Reward

```text
+100
```

Awarded when the ball reaches the target area.

### Boundary Penalty

```text
-100
```

Applied when the ball leaves the arena boundaries.

---

## Episode Termination Conditions

An episode ends when one of the following conditions is met:

1. The ball reaches the target.
2. The ball leaves the arena boundaries.
3. The maximum number of simulation steps is reached.

---

## Expert Controller

A heuristic PD (Proportional-Derivative) controller was implemented to generate expert demonstrations.

Controller formula:

```python
action_x = dx * Kp - vx * Kd
action_y = dy * Kp - vy * Kd
```

Where:

- `dx`, `dy` are distances to the target
- `vx`, `vy` are current velocities
- `Kp` is the proportional gain
- `Kd` is the damping gain

This controller guides the ball toward the target while reducing overshoot.

---

## Environment Validation

The environment was tested using randomly generated start and target positions.

### Results

- Successful target reach rate: 10/10 episodes
- Stable movement behaviour
- Correct reward calculation
- Correct episode termination logic

---

## Stage Status

**Stage 1: Completed**

The simulation environment is fully operational and ready for expert demonstration collection and supervised learning.