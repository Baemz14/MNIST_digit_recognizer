import torch

class DigitCNN(torch.nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.maxpool1 = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = torch.nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.maxpool2 = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = torch.nn.Linear(7*7*32, 128)
        self.fc2 = torch.nn.Linear(128, 10)

        self.loss_func = torch.nn.CrossEntropyLoss()

    def forward(self, x):
        x0 = x.reshape(-1, 1, 28, 28)
        x1 = torch.relu(self.conv1(x0))
        x2 = self.maxpool1(x1)
        x3 = torch.relu(self.conv2(x2))
        x4 = self.maxpool2(x3)
        x5 = torch.flatten(x4, start_dim=1)
        x6 = torch.relu(self.fc1(x5))
        x7 = self.fc2(x6)
        return x7
    
    def back_prop(self, x, y, lr):
        outputs = self.forward(x)
        loss = self.loss_func(outputs, y)

        loss.backward()

        with torch.no_grad():
            for param in self.parameters():
                param -= lr * param.grad

        self.zero_grad()