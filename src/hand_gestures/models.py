"""Network definitions. Add new models to MODELS to make them available from a config file."""

from torch import nn


class BaselineCNN(nn.Module):
    """PyTorch port of the first Keras model, for 128x128 inputs.

    The output has no softmax because nn.CrossEntropyLoss applies it internally.
    """

    def __init__(self, num_classes: int, in_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


MODELS = {"baseline_cnn": BaselineCNN}
