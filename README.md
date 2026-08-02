# Rolling Ball Control using Multiple Learning Approaches

## Project Overview

This repository explores several approaches to controlling a rolling ball in a physics simulation.

The project is divided into several independent stages.

---

## Documentation

- [Project Overview](docs/01_project_overview.md)
- [Supervised Learning](docs/02_supervised_learning.md)
- [Environment Design](docs/environment_design.md)
- [Project Plan](docs/project_plan.md)


---

## Learning Pipeline

PD Controller

↓

Supervised Learning

↓

Imitation Learning

↓

Reinforcement Learning

↓

Curved Environment

---

## Repository Structure

```text
Ball-Learning-Simulation/
│
├── README.md                  
│
├── docs/
│   ├── 01_project_overview.md
│   ├── 02_supervised_learning.md
│   ├── 03_reinforcement_learning.md
│   ├── 04_curved_space.md
│   ├── 05_experiments.md
│   ├── 06_results.md
│   ├── 07_future_work.md
│   ├── environment_design.md
│   ├── project_plan.md
│   └── results/
│           ├── supervised_learning/
│           └── reinforcement_learning/
│
├── src/
│    ├── ball_env.py
│    ├── data_collection.py
│    ├── expert_controller.py
│    ├── imitation_model.py
│    ├── test_imitatiom.py
│    ├── train_imitation.py 
│
├── models/
├── main.py
├── environment.yml
├── .gitignore
└── requirements.txt
```
