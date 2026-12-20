
import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):

    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 5)
        self.conv2 = nn.Conv2d(32, 64, 5)
        self.fc1 = nn.Linear(6144, 128)
        self.fc2 = nn.Linear(128, 128)
        self.flatten = nn.Flatten()
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        # Normalize the final embedding
        x = F.normalize(x, p=2, dim=1)
        return x

if __name__ == "__main__":

    model = SiameseNetwork()
    sample = torch.randn(4, 1, 62, 47)
    output = model(sample)

    print("Output shape:", output.shape)
    print("Embedding norms:", torch.norm(output, dim=1))