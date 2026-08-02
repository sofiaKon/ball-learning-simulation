# Project Overview

## Introduction

This project investigates different approaches for controlling a rolling ball in a physics simulation. Instead of implementing only a reinforcement learning agent, the project follows a progressive learning pipeline, allowing different machine learning methods to be compared under the same environment.

The objective is to study how various learning strategies perform when solving the same navigation task and to analyze their advantages, limitations, and training behavior.

---

## Learning Stages

The project is organized into several consecutive stages:

1. Classical PD controller
2. Supervised learning from generated data
3. Imitation learning using expert demonstrations
4. Reinforcement learning
5. Curved-space environment (future extension)

Each stage builds upon the previous one while using the same physics simulation whenever possible.

---

## Environment

The simulation is implemented in PyBullet.

The environment contains:

- a rolling ball;
- a flat plane;
- a randomly generated starting position;
- a randomly generated target position;
- configurable physics parameters.

The agent must move the ball to the target while minimizing the number of simulation steps.

---

## Technologies

- Python
- PyBullet
- Gymnasium
- Stable-Baselines3
- PyTorch
- NumPy
- pandas
- matplotlib

---

## Research Goals

The project aims to compare different learning approaches using identical evaluation conditions.

The comparison focuses on:

- success rate;
- trajectory quality;
- convergence speed;
- training stability;
- generalization to unseen starting positions;
- computational efficiency.

Future work will investigate learning in non-Euclidean (curved) environments.