"""Small position-aware PyTorch CNN for left and top print-margin shares."""

import cv2
import torch
from torch import nn


class CentringCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 6)), nn.Flatten(),
            nn.Linear(32 * 8 * 6, 64), nn.ReLU(), nn.Linear(64, 2), nn.Sigmoid(),
        )

    def forward(self, batch):
        return self.layers(batch)


def input_tensor(card):
    rgb = cv2.cvtColor(cv2.resize(card, (96, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)


def load_centring(path):
    model = CentringCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_centring(model, card):
    left, top = model(input_tensor(card).unsqueeze(0))[0].tolist()
    return left, top
