import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepTextureCNN(nn.Module):
    """
    Lightweight CNN for deep skin texture classification.
    Input: 64x64 RGB face region (iris or skin patch).
    Output: 2-class logits [Spoof, Real].
    """
    def __init__(self):
        super(DeepTextureCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1   = nn.Linear(64 * 8 * 8, 128)
        self.fc2   = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 64x64 -> 32x32
        x = self.pool(F.relu(self.conv2(x)))   # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv3(x)))   # 16x16 -> 8x8
        x = x.view(-1, 64 * 8 * 8)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
