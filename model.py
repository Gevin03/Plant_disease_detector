"""Step 2: the two models, and how to save and load them.

Both models have the same three parts, so the rest of the code treats them alike:
    features   -> finds patterns in the image
    avgpool    -> summarises each pattern as one number
    classifier -> turns those numbers into one score per disease
"""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

import config


def conv_block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Find patterns with a convolution, then halve the image size."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    """A small CNN trained from scratch, used as the score to beat."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patterns = self.avgpool(self.features(images))
        return self.classifier(patterns.flatten(1))


def build_efficientnet(num_classes: int, pretrained: bool) -> nn.Module:
    """EfficientNet-B0 with its last layer replaced to predict our classes."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def build_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if name == "baseline":
        return BaselineCNN(num_classes)
    if name == "efficientnet":
        return build_efficientnet(num_classes, pretrained)
    raise ValueError(f"Unknown model: {name}")


def save_model(model: nn.Module, name: str, class_names: list[str]) -> None:
    config.MODELS_DIR.mkdir(exist_ok=True)
    checkpoint = {"class_names": class_names, "weights": model.state_dict()}
    torch.save(checkpoint, config.MODELS_DIR / f"{name}.pt")


def load_model(name: str, device: torch.device = config.DEVICE) -> tuple[nn.Module, list[str]]:
    """Load a trained model, ready to predict, and its class names."""
    path = config.MODELS_DIR / f"{name}.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    class_names = checkpoint["class_names"]
    model = build_model(name, len(class_names))
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), class_names
