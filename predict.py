"""Step 5: predict the disease in one image and show where the model looked.

python predict.py path/to/leaf.jpg
"""

import argparse
from dataclasses import dataclass

import matplotlib
import numpy as np
import torch
from PIL import Image

import config
from dataset import test_transform
from model import load_model
from treatments import DISEASES


@dataclass
class Prediction:
    class_name: str
    confidence: float  # 0 to 1
    top_classes: list[tuple[str, float]]  # the three most likely classes
    heatmap: np.ndarray  # 0 to 1, high where the model looked


def predict(image: Image.Image, model: torch.nn.Module, class_names: list[str]) -> Prediction:
    """Predict the disease and explain the answer with Grad-CAM."""
    device = next(model.parameters()).device
    batch = test_transform(image.convert("RGB")).unsqueeze(0).to(device)

    # Run the model in two halves, so we can look at the patterns in between.
    with torch.no_grad():
        features = model.features(batch)
    features.requires_grad_()
    scores = model.classifier(model.avgpool(features).flatten(1))[0]

    probabilities = scores.softmax(dim=0)
    top = probabilities.topk(3)
    top_classes = [
        (class_names[index], confidence)
        for confidence, index in zip(top.values.tolist(), top.indices.tolist())
    ]
    class_name, confidence = top_classes[0]
    heatmap = grad_cam(features, scores.max())
    return Prediction(class_name, confidence, top_classes, heatmap)


def grad_cam(features: torch.Tensor, score: torch.Tensor) -> np.ndarray:
    """Weight each pattern by how much it raised the score, then add them up."""
    gradients = torch.autograd.grad(score, features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = (weights * features).sum(dim=1).relu()[0]
    heatmap = heatmap / (heatmap.max() + 1e-8)
    return heatmap.detach().cpu().numpy()


def draw_heatmap(image: Image.Image, heatmap: np.ndarray, strength: float = 0.45) -> Image.Image:
    """Lay the heatmap over the image. Red is where the model looked most."""
    image = image.convert("RGB")
    smooth = Image.fromarray(np.uint8(heatmap * 255)).resize(image.size, Image.Resampling.BICUBIC)
    colors = matplotlib.colormaps["jet"](np.asarray(smooth))[:, :, :3]
    return Image.blend(image, Image.fromarray(np.uint8(colors * 255)), strength)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect the disease in a leaf photo.")
    parser.add_argument("image", help="path to a JPG or PNG photo")
    image = Image.open(parser.parse_args().image)

    model, class_names = load_model(config.APP_MODEL)
    result = predict(image, model, class_names)
    disease = DISEASES[result.class_name]
    print(f"Detected:         {disease['name']} ({result.confidence:.1%} confident)")
    print(f"Suggested action: {disease['action']}")


if __name__ == "__main__":
    main()
