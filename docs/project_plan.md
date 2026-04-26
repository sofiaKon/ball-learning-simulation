# Project Plan

## Project Name

Ball Learning Simulation

## Goal

The goal of this project is to train a virtual ball to roll on a plane toward a target.

## Minimal Scenario

- The environment is a 2D plane inside a 3D world.
- A ball starts from a random position.
- A target is placed at a random position.
- The ball must reach the target in the minimum number of steps.

## Learning Methods

### 1. Imitation Learning

The model learns from expert demonstrations.

### 2. Reinforcement Learning

The model learns by interacting with the environment and receiving rewards.

## State

The state includes:

- ball position
- ball velocity
- target position

## Action

The action is a 2D force vector:

- force_x
- force_y

## Reward

The reward is based on the distance between the ball and the target.

## Success Condition

The episode is successful if the ball reaches the target within a small distance threshold.

## Tools

- Python
- Gymnasium
- PyBullet
- Stable-Baselines3
- PyTorch
- GitHub