# Snake Game AI using Reinforcement Learning (Q-Learning)

A mini project demonstrating core Reinforcement Learning concepts through a Snake game agent trained using **Q-Learning** (Off-policy Temporal Difference Control).

## Concepts Covered

| Unit | Topic | Implementation |
|------|-------|---------------|
| I | Agent-Environment Interface, States, Actions, Rewards | `SnakeEnv` class |
| II | Epsilon-Greedy Exploration (k-armed Bandit) | `choose_action()` method |
| III | Bellman Optimality Equation | Q-value update in `learn()` |
| IV | Q-Learning (Off-policy TD Control) | `QLearningAgent` class |
| VI | RL Applications & Case Studies | Snake AI as RL application |

## How It Works

- The snake (agent) navigates a 10×10 grid (environment)
- State is encoded as 11 boolean features: danger detection, current direction, food direction
- The agent learns via Q-Learning with epsilon-greedy exploration
- After 5000 training episodes, the snake learns to chase food and avoid death

## Setup & Run

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install pygame-ce numpy

# Train + Play (recommended)
python snake_rl.py

# Train only
python snake_rl.py train

# Play with saved model
python snake_rl.py play
```

## Controls (Visual Demo)

| Key | Action |
|-----|--------|
| ↑ | Speed up |
| ↓ | Slow down |
| R | Restart game |
| ESC | Quit |

## Training Results

| Metric | Value |
|--------|-------|
| Episodes | 5,000 |
| Final Avg Score | ~14.5 |
| Best Score | 30 |
| Q-Table States | ~256 |

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning Rate (α) | 0.1 |
| Discount Factor (γ) | 0.9 |
| Epsilon (start → end) | 1.0 → 0.01 |
| Epsilon Decay | 0.995 |
| Grid Size | 10×10 |

## Tech Stack

- Python 3
- NumPy
- Pygame-CE

## Project Structure

```
SnakeRL/
├── snake_rl.py          # Complete project (env + agent + training + visualization)
├── q_table.pkl          # Saved trained model (generated after training)
├── Snake_RL_Manual.pdf  # Detailed explanation of all concepts
└── README.md
```
