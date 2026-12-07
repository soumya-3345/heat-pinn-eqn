
import torch
from torch import nn


class HeatPINN(nn.Module):
    def __init__(self, hidden_units=32):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.network(inputs)



