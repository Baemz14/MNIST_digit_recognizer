import torch
from torch import nn
import torch.optim as optim

class DigitNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.flatten = nn.Flatten()
        self.activation = nn.ReLU()
        
        self.input = nn.Linear(784, 128)
        self.hidden = nn.Linear(128, 64)
        self.output = nn.Linear(64, 10)

        self.optimizer = optim.SGD(self.parameters(), lr=0.01)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.flatten(x)
        y1 = self.activation(self.input(x))
        y2 = self.activation(self.hidden(y1))
        y3 = self.output(y2)
        return y3

    def back_prop(self, x, y_target):
        self.optimizer.zero_grad()
        y_pred = self.forward(x).float()
        loss = self.criterion(y_pred, y_target.squeeze())
        loss.backward()
        self.optimizer.step()