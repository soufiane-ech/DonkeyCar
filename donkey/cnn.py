"""
CNN driver: camera image (+ current speed) -> steering, throttle, brake.

preprocess() is shared by training and driving, so both always see exactly
the same input. The model never receives cte, position or track nodes.
"""

from pathlib import Path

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


class _BasicBlock(nn.Module):
    """ResNet basic block, same parameter names as torchvision (ImageNet weights load as is)."""

    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
                           if stride != 1 or i != o else None)

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + idt)


class _ResNet18Stem(nn.Module):
    """First half of ResNet18 (conv1 .. layer2): 64x160 image -> 128 x 8 x 20 feature map.
    Generic low/mid-level features (edges, lines, textures) learnt on ImageNet: they do not
    depend on the colours or decor of our few training tracks, which is what generalises."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(_BasicBlock(64, 64, 1), _BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(_BasicBlock(64, 128, 2), _BasicBlock(128, 128, 1))

    def forward(self, x):
        return self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(self.conv1(x))))))


class DriveNetR(nn.Module):
    """Multi-track network ("r18l2"): ImageNet-pretrained ResNet18 stem + small driving head.

    - every image is standardised (its own mean / std): brightness and contrast of a track
      no longer matter;
    - the head keeps the spatial layout (where the road is in the image) through a 1x1
      conv + flatten, instead of a global pooling that would throw it away.
    Same inputs / outputs as DriveNet. ~0.9 M parameters, ~15 ms per image on the PC CPU
    (TorchScript-frozen by CnnDriver)."""

    arch = "r18l2"

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.backbone = _ResNet18Stem()
        self.reduce = nn.Sequential(nn.Conv2d(128, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        n = 32 * (IN_H // 8) * (IN_W // 8)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n, 128), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Linear(128 + 1, 64), nn.ReLU(inplace=True), nn.Linear(64, 3))

    def forward(self, x, speed):
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True) + 0.05
        z = self.head(self.reduce(self.backbone((x - m) / s)))
        out = self.out(torch.cat([z, speed], dim=1))
        return torch.tanh(out[:, :1]), torch.sigmoid(out[:, 1:2]), out[:, 2:3]

    def load_imagenet(self) -> int:
        """Copy torchvision's ImageNet ResNet18 weights into the stem (needs torchvision + Internet;
        only used for training on Kaggle). Returns the number of tensors copied."""
        import torchvision
        ref = torchvision.models.resnet18(weights="IMAGENET1K_V1").state_dict()
        own = self.backbone.state_dict()
        kept = {k: ref[k] for k in own if k in ref and ref[k].shape == own[k].shape}
        self.backbone.load_state_dict(kept, strict=False)
        return len(kept)


def build_model(meta: dict) -> nn.Module:
    """Network described by a checkpoint's meta (older checkpoints: DriveNet)."""
    if meta.get("arch") == DriveNetR.arch:
        return DriveNetR()
    return DriveNet(width=meta.get("width", 1.0))


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float().div_(255.0)


def _load(path: str):
    ckpt = torch.load(path, map_location="cpu")
    meta = ckpt.get("meta", {})
    model = build_model(meta)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if meta.get("arch") == DriveNetR.arch:
        # trace + freeze (BatchNorm folded into the convs): ~2x faster on this CPU
        x, v = torch.zeros(1, 3, IN_H, IN_W), torch.zeros(1, 1)
        with torch.no_grad():
            model = torch.jit.optimize_for_inference(torch.jit.freeze(torch.jit.trace(model, (x, v))))
            for _ in range(3):
                model(x, v)
    return model, meta


class CnnDriver:
    """path = one checkpoint, or several joined by '+' (ensemble: the steering, throttle and
    brake outputs of the networks are averaged; brake rules come from the first one)."""

    def __init__(self, path: str):
        torch.set_num_threads(2)
        loaded = [_load(p) for p in path.split("+")]
        self.models = [m for m, _ in loaded]
        self.model = self.models[0]
        self.meta = loaded[0][1]
        if len(loaded) > 1:
            self.meta = dict(self.meta, ensemble=[Path(p).stem for p in path.split("+")])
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
        outs = [m(x, v) for m in self.models]
        steer = sum(float(o[0][0, 0]) for o in outs) / len(outs)
        thr = sum(float(o[1][0, 0]) for o in outs) / len(outs)
        p = sum(float(torch.sigmoid(o[2])[0, 0]) for o in outs) / len(outs)
        if self.brake_mode == "regression":
            brake = p if p > 0.05 else 0.0
        else:
            brake = BRAKE_VALUE if p > BRAKE_THRESHOLD else 0.0
        if self.min_brake_speed is not None and tel.speed < self.min_brake_speed:
            brake = 0.0
        return steer, 0.0 if brake else thr, brake
