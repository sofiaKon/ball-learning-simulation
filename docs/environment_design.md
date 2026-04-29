# Ball Rolling Environment Design

## Project Goal

The goal of this environment is to train an agent to control a ball and make it roll straight toward a target.

## Physics Model

This project uses a simplified rigid-body physics model.

The environment includes:

- a ball with mass and radius
- a flat surface
- friction
- gravity
- limited external force
- discrete simulation steps

## Ball Parameters

| Parameter      | Value           |
|---             |---:             |
| Mass           | 1.0 kg          |
| Radius         | 0.2 m           |
| Start position | (0.0, 0.0, 0.2) |

## World Parameters

| Parameter          | Value           |
|---                 |---:             |
| Gravity            | -9.8 m/s²       |
| Friction           | 0.5             |
| PyBullet time step | 1 / 240 s       |
| Action repeat      | 4               |

## Action Space

The agent controls external force applied to the ball.

```text
action = [force_x, force_y]
```
Each force value is limited:

```text
force_x ∈ [-10, 10]
force_y ∈ [-10, 10]
```

## Observation Space

The agent observes:

```text
state = [x, y, vx, vy, target_x, target_y]
```

Where:

x, y are the ball position coordinates
vx, vy are the ball velocity components
target_x, target_y are the target coordinates
Simulation Step

## Each environment step follows this process:

The agent chooses an action.
The force is clipped to the allowed range.
The force is applied to the ball.
PyBullet updates the physics simulation.
The new ball state is returned.
The reward is calculated.
The environment checks whether the episode is finished.

## Target

The target position is:

```text
target_position = (5.0, 0.0)
```
## Episode Termination

An episode ends when one of the following conditions is met:

The ball reaches the target.
The maximum number of steps is reached.
The ball moves too far away from the allowed area.

| Condition        |          Value |
| ---------------- | -------------: |
| Success distance |        < 0.3 m |
| Max steps        |            300 |
| Failure boundary | abs(y) > 3.0 m |

