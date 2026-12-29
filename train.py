"""Step 3: train the models.

python train.py                 trains both models
python train.py efficientnet    trains only one
"""

import argparse
import json
import time

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

import config
from dataset import find_images, make_loader, split_images
from model import build_model, save_model

USE_GPU = config.DEVICE.type == "cuda"


def make_loss(train_labels: list[int]) -> nn.Module:
    """Make mistakes on rare classes cost more, because some classes are 20x smaller."""
    weights = compute_class_weight("balanced", classes=np.unique(train_labels), y=train_labels)
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32)).to(config.DEVICE)


def train_one_epoch(model, loader, loss_function, optimizer, scheduler, scaler) -> float:
    """Show the model every training image once. Returns the average loss."""
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)

        # Mixed precision: faster on a GPU and uses less memory.
        with torch.autocast(config.DEVICE.type, enabled=USE_GPU):
            loss = loss_function(model(images), labels)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def measure_accuracy(model, loader) -> float:
    model.eval()
    correct = 0
    for images, labels in loader:
        with torch.autocast(config.DEVICE.type, enabled=USE_GPU):
            predictions = model(images.to(config.DEVICE)).argmax(dim=1)
        correct += (predictions.cpu() == labels).sum().item()
    return correct / len(loader.dataset)


def train(name: str, train_loader, val_loader, class_names: list[str]) -> None:
    """Train one model and keep the version with the best validation accuracy."""
    print(f"\nTraining {name} on {config.DEVICE}", flush=True)
    torch.manual_seed(config.SEED)
    epochs = config.EPOCHS[name]

    model = build_model(name, len(class_names), pretrained=True).to(config.DEVICE)
    loss_function = make_loss(train_loader.dataset.labels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE[name])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.LEARNING_RATE[name], total_steps=epochs * len(train_loader)
    )
    scaler = torch.amp.GradScaler(enabled=USE_GPU)

    history, best_accuracy = [], 0.0
    for epoch in range(1, epochs + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_function, optimizer, scheduler, scaler)
        accuracy = measure_accuracy(model, val_loader)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            save_model(model, name, class_names)
        history.append({"epoch": epoch, "train_loss": loss, "val_accuracy": accuracy})
        (config.OUTPUTS_DIR / f"history_{name}.json").write_text(json.dumps(history, indent=2))
        print(
            f"  epoch {epoch}/{epochs}  loss {loss:.4f}  "
            f"val accuracy {accuracy:.2%}  ({time.time() - start:.0f}s)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the leaf disease models.")
    parser.add_argument("models", nargs="*", help="baseline, efficientnet (default: both)")
    names = parser.parse_args().models or list(config.EPOCHS)
    for name in names:
        if name not in config.EPOCHS:
            parser.error(f"unknown model '{name}', choose from: {', '.join(config.EPOCHS)}")

    images = find_images()
    class_names = sorted(images["class_name"].unique())
    splits = split_images(images)
    train_loader = make_loader(splits["train"], class_names, training=True)
    val_loader = make_loader(splits["val"], class_names, training=False)

    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    for name in names:
        train(name, train_loader, val_loader, class_names)


if __name__ == "__main__":
    main()
