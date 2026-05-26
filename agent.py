import torch
import torch.nn as nn
import numpy as np
import random
from collections import deque
from model import DQN


class Agent:
    def __init__(self):
        # device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using:", self.device)

        # models
        self.model = DQN().to(self.device)
        self.target_model = DQN().to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())

        # replay memory
        self.memory = deque(maxlen=10000)
        self.batch_size = 64

        # epsilon-greedy
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

        # RL params
        self.gamma = 0.99
        self.lr = 0.001

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr
        )

        self.loss_fn = nn.MSELoss()

        # target network update
        self.steps = 0
        self.target_update_freq = 500


    def remember(self, state, action, reward, next_state, done):
        self.memory.append(
            (state, action, reward, next_state, done)
        )


    def get_action(self, board):
        if random.random() < self.epsilon:
            return random.randint(0, 3)

        return self.model.get_move(board)


    def board_to_tensor(self, board):
        flat = board.flatten().astype(np.float32)

        # avoid log2(0) warning
        mask = flat > 0
        flat[mask] = np.log2(flat[mask])

        return torch.tensor(
            flat,
            dtype=torch.float32
        ).to(self.device)


    def train(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.stack(
            [self.board_to_tensor(s) for s in states]
        )

        next_states = torch.stack(
            [self.board_to_tensor(s) for s in next_states]
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long
        ).to(self.device)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32
        ).to(self.device)

        dones = torch.tensor(
            dones,
            dtype=torch.float32
        ).to(self.device)

        # current Q
        current_q = self.model(states)\
            .gather(1, actions.unsqueeze(1))\
            .squeeze()

        # target Q
        with torch.no_grad():
            max_next_q = self.target_model(next_states).max(1)[0]

            target_q = rewards + \
                       self.gamma * max_next_q * (1 - dones)

        # backprop
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


        # target sync
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_model.load_state_dict(
                self.model.state_dict()
            )

        return loss.item()