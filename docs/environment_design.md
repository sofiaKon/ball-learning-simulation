# Ball Rolling Environment Design

## Project Goal

The goal of this environment is to train an agent to control a rolling ball and navigate it toward a target while minimizing the number of simulation steps.

---

## Physics Model

The environment uses a simplified rigid-body physics model implemented in PyBullet.

The simulation includes:

- a ball with configurable mass and radius;
- a flat plane;
- gravity;
- surface friction;
- bounded external control forces;
- discrete simulation steps.

---

## Ball Parameters

| Parameter | Value |
|-----------|------:|
| Mass | 1.0 kg |
| Radius | 0.2 m |

---

## World Parameters

| Parameter | Value |
|-----------|------:|
| Gravity | -9.8 m/s² |
| Friction | 0.5 |
| PyBullet time step | 1 / 240 s |
| Action repeat | 4 |

---

## Action Space

The agent outputs a continuous two-dimensional force vector:

```text
action = [force_x, force_y]
```

Each component is clipped to the following range:

```text
force_x ∈ [-10, 10]
force_y ∈ [-10, 10]
```

The resulting force is applied to the center of the ball in the horizontal plane.

---

## Observation Space

Each observation consists of six continuous values:

```text
state = [x, y, vx, vy, target_x, target_y]
```

where

- `x`, `y` — ball position;
- `vx`, `vy` — ball linear velocity;
- `target_x`, `target_y` — target position.

---

## Environment Step

Each environment step follows the same sequence:

1. The agent predicts an action.
2. The action is clipped to the allowed force range.
3. The force is applied to the ball.
4. PyBullet advances the physics simulation.
5. The new observation is obtained.
6. The reward is computed.
7. The environment checks whether the episode has terminated.

---

## Target

At the beginning of each episode, a target position is generated randomly within the valid workspace.

The target coordinates are represented as

```text
target_position = (target_x, target_y)
```

where both `target_x` and `target_y` are sampled randomly according to the environment configuration.

---

## Episode Termination

An episode terminates when one of the following conditions is satisfied:

- the ball reaches the target;
- the maximum number of simulation steps is exceeded;
- the ball leaves the valid simulation area.

| Condition | Value |
|-----------|------:|
| Success distance | < 0.3 m |
| Maximum steps | 500 |
| Failure boundary | abs(y) > 3.0 m |