# test_checkpoint.py
from agent import Agent
from game import Game2048
import torch
import numpy as np

def test(checkpoint, games=100):
    agent = Agent()
    agent.model.load_state_dict(torch.load(checkpoint, map_location=agent.device))
    agent.epsilon = 0.0

    scores = []
    tiles = []

    for _ in range(games):
        game = Game2048()
        state = game.reset()
        done = False
        steps = 0
        while not done and steps < 5000:
            action = agent.model.get_move(state)
            state, _, done = game.step(action)
            steps += 1
        scores.append(game.score)
        tiles.append(int(game.board.max()))

    print(f"{checkpoint}")
    print(f"  Avg score:    {sum(scores)/len(scores):.0f}")
    print(f"  Best score:   {max(scores)}")
    print(f"  Best tile:    {max(tiles)}")
    print(f"  128+ rate:    {sum(1 for t in tiles if t >= 128)/len(tiles)*100:.0f}%")
    print(f"  256+ rate:    {sum(1 for t in tiles if t >= 256)/len(tiles)*100:.0f}%")

test("checkpoint_7500.pth")
