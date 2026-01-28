import torch
import torch.nn as nn
import torch.nn.functional as F


class BrailleCNN(nn.Module):
    """
    Simple CNN for Braille character classification.
    Input shape: [batch_size, 1, 64, 64]
    Output: logits for 26 classes (a–z)
    """

    def __init__(self, num_classes=26):
        super(BrailleCNN, self).__init__()

        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # -> [32, 32, 32]

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # -> [64, 16, 16]

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)           # -> [128, 8, 8]
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return x
