# Ball Learning Simulation

This is an educational machine learning project where a virtual ball learns to roll on a plane toward a target.

## Project Goal

The goal is to compare two learning approaches:

1. Supervised / imitation learning
2. Reinforcement learning

## Minimal Scenario

- A ball is placed on a 2D plane inside a 3D simulation.
- The ball starts from a random position.
- A target position is generated.
- The agent must learn to move the ball toward the target in the minimum number of steps.

## Main Tools

- Python
- Gymnasium
- PyBullet
- Stable-Baselines3
- PyTorch
- NumPy
- pandas
- matplotlib

## Project Structure

```text
src/          source code
data/         datasets and demonstrations
models/       trained models
assets/       3D models and textures
outputs/      logs, plots and videos
docs/         documentation