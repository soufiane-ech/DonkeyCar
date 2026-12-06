"""
CNN driver: camera image (+ current speed) -> steering, throttle, brake.

preprocess() is shared by training and driving, so both always see exactly
the same input. The model never receives cte, position or track nodes.
"""

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# 320x240 camera: rows above ~CROP_TOP are walls/ceiling, rows below CROP_BOTTOM
# show the car's own hood.
CROP_TOP, CROP_BOTTOM = 80, 215
IN_H, IN_W = 64, 160
SPEED_SCALE = 5.0
BRAKE_VALUE = 0.3          # brake applied when the CNN predicts "brake" (= autopilot's value)
BRAKE_THRESHOLD = 0.5


def preprocess(img: np.ndarray) -> np.ndarray:
    """(240, 320, 3) uint8 RGB -> (IN_H, IN_W, 3) uint8."""
    crop = img[CROP_TOP:CROP_BOTTOM]
    return np.array(Image.fromarray(crop).resize((IN_W, IN_H), Image.BILINEAR))


class DriveNet(nn.Module):
    """PilotNet-style CNN (~1M parameters), small enough to train on a CPU."""

    def __init__(self, width: float = 1.0):
        """width scales every layer (1.0 = original ~1M-parameter model; 1.5 = "wide")."""
        super().__init__()

        def block(i, o, k, s):
            return nn.Sequential(nn.Conv2d(i, o, k, s, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU())

        c = [int(round(ch * width)) for ch in (24, 32, 48, 64, 64)]
        self.features = nn.Sequential(
            block(3, c[0], 5, 2), block(c[0], c[1], 5, 2), block(c[1], c[2], 3, 2),
            block(c[2], c[3], 3, 1), block(c[3], c[4], 3, 1), nn.Flatten())
        n = c[4] * (IN_H // 8) * (IN_W // 8)
        h1, h2 = int(round(100 * width)), int(round(50 * width))
        self.head = nn.Sequential(nn.Linear(n + 1, h1), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 3))

    def forward(self, x, speed):
        # x: (B, 3, H, W) float in [0, 1]; speed: (B, 1) scaled
        z = torch.cat([self.features(x), speed], dim=1)
        out = self.head(z)
        # steering [-1, 1], throttle [0, 1], brake logit (P(brake) = sigmoid)
        return torch.tanh(out[:, :1]), torch.sigmoid(out[:, 1:2]), out[:, 2:3]


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float().div_(255.0)


class CnnDriver:
    def __init__(self, path: str):
        ckpt = torch.load(path, map_location="cpu")
        self.model = DriveNet(width=ckpt.get("meta", {}).get("width", 1.0))
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        torch.set_num_threads(2)
        self.meta = ckpt.get("meta", {})
        # "binary": brake on/off at BRAKE_VALUE (models up to cnn.pt v3)
        # "regression": third output = brake amount in [0, 1] (sigmoid)
        self.brake_mode = self.meta.get("brake_mode", "binary")
        # The teacher never brakes below its minimum target speed; models that store
        # this speed (multi-track models) apply the same rule. Without it the CNN can
        # brake to a stop in a corner it usually reaches at speed (generated_track,
        # node 7 after the start) and stay stopped: the image no longer changes.
        # Older models (cnn_fast_v1, ...) have no such field -> unchanged behaviour.
        self.min_brake_speed = self.meta.get("min_brake_speed")

    @torch.no_grad()
    def __call__(self, tel):
        x = to_tensor(preprocess(tel.image())[None])
        v = torch.tensor([[tel.speed / SPEED_SCALE]], dtype=torch.float32)
        steer, thr, brake_out = self.model(x, v)
        p = float(torch.sigmoid(brake_out)[0, 0])
        if self.brake_mode == "regression":
            brake = p if p > 0.05 else 0.0
        else:
            brake = BRAKE_VALUE if p > BRAKE_THRESHOLD else 0.0
        if self.min_brake_speed is not None and tel.speed < self.min_brake_speed:
            brake = 0.0
        return float(steer[0, 0]), 0.0 if brake else float(thr[0, 0]), brake
