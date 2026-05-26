import matplotlib.pyplot as plt
from agent import Agent
from game import Game2048
import torch
import numpy as np
import time
import json
import os

EPISODES = 10000

agent = Agent()
scores = []
max_tiles = []
avgs = []
epsilons = []
stats_file = "training_stats.json"

# load previous stats if resuming
if os.path.exists(stats_file):
    try:
        with open(stats_file, "r") as f:
            saved = json.load(f)
        scores    = saved.get("scores", [])
        max_tiles = saved.get("max_tiles", [])
        avgs      = saved.get("avgs", [])
        epsilons  = saved.get("epsilons", [])
        print(f"Resumed from episode {len(scores)}")
    except (json.JSONDecodeError, KeyError):
        print("Starting fresh")

# load checkpoint
checkpoint_path = "checkpoint_6500.pth"
if os.path.exists(checkpoint_path):
    agent.model.load_state_dict(torch.load(checkpoint_path, map_location=agent.device))
    agent.target_model.load_state_dict(torch.load(checkpoint_path, map_location=agent.device))
    agent.epsilon = 0.010
    print(f"Loaded {checkpoint_path}")

overall_start = time.time()

for episode in range(len(scores), EPISODES):

    game = Game2048()
    state = game.reset()
    done = False
    step_count = 0
    episode_start = time.time()

    while not done and step_count < 3000:
        action = agent.get_action(state)
        next_state, reward, done = game.step(action)

        board_changed = not np.array_equal(state, next_state)

        if not board_changed:
            reward = -2
        else:
            merge_reward = reward / 100.0

            max_val = next_state.max()
            corners = [next_state[0,0], next_state[0,3],
                       next_state[3,0], next_state[3,3]]
            corner_bonus = 1.0 if max_val in corners else 0.0

            empty_bonus = np.sum(next_state == 0) * 0.1

            # monotonicity bonus
            mono = 0
            for i in range(4):
                row = next_state[i]
                if all(row[j] >= row[j+1] for j in range(3)):
                    mono += 0.5
                if all(row[j] <= row[j+1] for j in range(3)):
                    mono += 0.5
                col = next_state[:, i]
                if all(col[j] >= col[j+1] for j in range(3)):
                    mono += 0.5
                if all(col[j] <= col[j+1] for j in range(3)):
                    mono += 0.5
            mono_bonus = mono * 0.1

            reward = merge_reward + corner_bonus + empty_bonus + mono_bonus

        if done:
            reward = -10

        agent.remember(state, action, reward, next_state, done)

        if step_count % 4 == 0:
            agent.train()

        state = next_state
        step_count += 1

        if step_count % 1000 == 0:
            print(
                f"  Episode {episode} still running... "
                f"Steps: {step_count} | Score: {game.score}"
            )

    if agent.epsilon > agent.epsilon_min:
        agent.epsilon *= agent.epsilon_decay

    scores.append(int(game.score))
    max_tiles.append(int(game.board.max()))
    epsilons.append(float(agent.epsilon))

    episode_time = time.time() - episode_start

    print(
        f"Episode: {episode} | "
        f"Score: {game.score} | "
        f"Max Tile: {game.board.max()} | "
        f"Steps: {step_count} | "
        f"Time: {episode_time:.2f}s | "
        f"Epsilon: {agent.epsilon:.3f}"
    )

    if episode % 100 == 0 and episode > 0:
        avg = sum(scores[-100:]) / 100
        best = max(max_tiles[-100:])
        avgs.append(float(avg))
        print(f"--- Avg score (last 100): {avg:.0f} | Best tile: {best} ---")

    if episode % 50 == 0:
        with open(stats_file, "w") as f:
            json.dump({
                "scores":         scores,
                "max_tiles":      max_tiles,
                "avgs":           avgs,
                "epsilons":       epsilons,
                "best_score":     max(scores),
                "best_tile":      max(max_tiles),
                "total_episodes": episode,
                "last_avg":       avgs[-1] if avgs else 0
            }, f, indent=2)

    if episode % 500 == 0 and episode > 0:
        torch.save(agent.model.state_dict(), f"checkpoint_{episode}.pth")

# ── final save ────────────────────────────────────────────────────────────────
torch.save(agent.model.state_dict(), "dqn_2048_final.pth")

total_time = time.time() - overall_start
print(f"\nTraining complete in {total_time/60:.2f} minutes")
print(f"Best score: {max(scores)} | Best tile: {max(max_tiles)}")

with open(stats_file, "w") as f:
    json.dump({
        "scores":             scores,
        "max_tiles":          max_tiles,
        "avgs":               avgs,
        "epsilons":           epsilons,
        "best_score":         max(scores),
        "best_tile":          max(max_tiles),
        "total_episodes":     EPISODES,
        "last_avg":           avgs[-1] if avgs else 0,
        "training_minutes":   round(total_time / 60, 2)
    }, f, indent=2)

# ── final graph ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("2048 DQN Training — Final", fontsize=13)

window = 100
rolling = [
    sum(scores[max(0, i - window):i + 1]) / min(i + 1, window)
    for i in range(len(scores))
]

axes[0, 0].plot(scores, alpha=0.3, color='steelblue')
axes[0, 0].plot(rolling, color='steelblue', linewidth=2)
axes[0, 0].set_title("Score per Episode")
axes[0, 0].set_xlabel("Episode")
axes[0, 0].set_ylabel("Score")

axes[0, 1].plot(max_tiles, alpha=0.6, color='coral')
axes[0, 1].set_title("Max Tile per Episode")
axes[0, 1].set_xlabel("Episode")
axes[0, 1].set_ylabel("Max Tile")
axes[0, 1].set_yscale('log', base=2)
axes[0, 1].set_yticks([32, 64, 128, 256, 512, 1024, 2048])
axes[0, 1].get_yaxis().set_major_formatter(plt.ScalarFormatter())

if avgs:
    axes[1, 0].plot(
        [i * 100 for i in range(len(avgs))],
        avgs, color='green', linewidth=2, marker='o', markersize=4
    )
axes[1, 0].set_title("Avg Score (every 100 episodes)")
axes[1, 0].set_xlabel("Episode")
axes[1, 0].set_ylabel("Avg Score")

axes[1, 1].plot(epsilons, color='purple', linewidth=1.5)
axes[1, 1].set_title("Epsilon Decay")
axes[1, 1].set_xlabel("Episode")
axes[1, 1].set_ylabel("Epsilon")
axes[1, 1].set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig("training_curve.png")
plt.show()