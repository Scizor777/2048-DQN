import torch
import torch.nn as nn
import numpy as np

class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(16, 256),   # 16 inputs (board tiles) → 256 neurons
            nn.ReLU(),            # activation — adds non-linearity
            nn.Linear(256, 128),  # 256 → 128 neurons
            nn.ReLU(),
            nn.Linear(128, 64),   # 128 → 64 neurons
            nn.ReLU(),
            nn.Linear(64, 4)      # 64 → 4 outputs (one per move)
        )

    def forward(self, x):
        return self.network(x)

    def get_move(self, board):
        # convert board to a tensor the network understands
        flat = board.flatten().astype(np.float32)
        # log2 transform — turns [0,2,4,8,16...] into [0,1,2,3,4...]
        # makes it much easier for the network to learn
        flat = np.where(flat > 0, np.log2(flat), 0)
        tensor = torch.tensor(flat).unsqueeze(0).to(next(self.parameters()).device)  # shape: [1, 16]
        
        with torch.no_grad():  # don't track gradients when just picking a move
            output = self.network(tensor)
        
        return torch.argmax(output).item()  # return index of highest score