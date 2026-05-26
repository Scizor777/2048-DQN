# 2048 DQN Agent

A Deep Q-Network (DQN) agent trained to play the 2048 puzzle game using Reinforcement Learning. Built from scratch in Python using PyTorch — no game framework, no pre-built RL library.

---

## Demo

![Training Curve](training_curve.png)

The agent trained over 10,000 episodes, improving from random play to consistently reaching 128–256 tiles with a peak average score of ~1600.

---

## How It Works

The agent uses **Deep Q-Learning (DQN)** — a reinforcement learning technique where a neural network learns to predict the value of each action given a board state.

**The learning loop:**
1. Agent observes the 4×4 board (16 numbers)
2. Picks a move (left/right/up/down) — random early on, learned later
3. Receives a reward based on merges, board structure, and tile position
4. Stores the experience in a replay buffer
5. Trains the network on random batches of past experiences

**Reward function:**
- Merge reward — scaled by the merged tile value
- Corner bonus — rewards keeping the highest tile in a corner
- Empty tile bonus — rewards keeping space open
- Monotonicity bonus — rewards tiles arranged in descending order (snake pattern)
- Invalid move penalty — punishes moves that don't change the board
- Death penalty — punishes losing the game

---

## Project Structure

```
2048-AI/
├── game.py               # 2048 game logic (board, moves, scoring)
├── model.py              # Neural network (DQN) — 16 inputs → 4 outputs
├── agent.py              # DQN agent (epsilon-greedy, replay buffer, training)
├── train.py              # Training loop with checkpointing and stats logging
├── test.py               # Evaluate a saved checkpoint
├── training_curve.png    # Training results graph
└── training_stats.json   # Full training history (scores, avgs, tiles)
```

---

## Architecture

```
Input: 16 tiles (log2 transformed)
         ↓
    Linear(16 → 256) + ReLU
         ↓
    Linear(256 → 128) + ReLU
         ↓
    Linear(128 → 64) + ReLU
         ↓
    Linear(64 → 4)
         ↓
Output: Q-values for [Left, Right, Up, Down]
```

---

## Training Results

| Metric | Value |
|---|---|
| Episodes trained | 10,000 |
| Training time | ~4.5 hours |
| Best score during training | 5,472 |
| Best tile during training | 512 |
| Peak avg score (100-ep window) | ~1600 |

**Pure model performance (no randomness, 100 games):**

| Metric | Value |
|---|---|
| Avg score | 948 |
| Best score | 2,700 |
| 128-tile rate | 50% |
| 256-tile rate | 7% |

---

## Setup

**Requirements:** Python 3.10+, CUDA-compatible GPU recommended

```bash
git clone https://github.com/Scizor777/2048-DQN.git
cd 2048-DQN
pip install -r requirements.txt
```

---

## Train from Scratch

```bash
python train.py
```

Training runs for 10,000 episodes by default. Checkpoints saved every 500 episodes to `.pth` files. Stats saved to `training_stats.json` every 50 episodes — training resumes automatically if interrupted.

---

## Test a Trained Model

```bash
python test.py
```

Runs 100 games with pure model (no randomness) and reports average score, best score, best tile, and 128+/256+ tile rates.

To test a specific checkpoint, edit `test.py`:
```python
test("checkpoint_7500.pth", games=100)
```

---

## Key Concepts

**Epsilon-greedy exploration** — agent starts fully random (ε=1.0) and gradually shifts to using its own predictions (ε=0.01) over ~1000 episodes. This ensures the agent explores the game before committing to a strategy.

**Experience replay** — agent stores the last 100,000 (state, action, reward, next_state) experiences and trains on random batches of 256. This breaks correlation between consecutive moves and stabilizes learning.

**Target network** — a second frozen copy of the network updated every 1000 steps. The main network trains against stable targets instead of chasing its own moving predictions.

**Log2 state representation** — board tiles [0, 2, 4, 8 ... 2048] are log2-transformed to [0, 1, 2, 3 ... 11] before being fed to the network, making the input scale uniform and easier to learn from.

---

## What I'd Improve Next

- Stronger reward shaping with tile-value-scaled merge rewards
- Convolutional layers instead of fully connected (board has spatial structure)
- Longer training with slower epsilon decay for more exploration
- Prioritized experience replay — train more on surprising/rare experiences

---

## Tech Stack

Python · PyTorch · NumPy · Matplotlib
