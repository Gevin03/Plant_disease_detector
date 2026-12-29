"""Step 4: test the trained models on images they have never seen.

python evaluate.py    saves all scores and charts to outputs/
"""

import json
import time

import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from dataset import find_images, make_loader, split_images
from model import load_model
from predict import draw_heatmap, predict
from treatments import display_name

MODEL_COLORS = {"baseline": "#7b5be0", "efficientnet": "#1a8a54"}
GREENS = LinearSegmentedColormap.from_list("greens", ["#ffffff", "#8fcfae", "#1a8a54", "#0f3a29"])


@torch.no_grad()
def predict_all(model, loader) -> tuple[list[int], list[int]]:
    """Return the true and the predicted class number of every image."""
    actual, predicted = [], []
    for images, labels in loader:
        scores = model(images.to(config.DEVICE))
        predicted += scores.argmax(dim=1).tolist()
        actual += labels.tolist()
    return actual, predicted


def measure_latency(name: str, runs: int = 20) -> float:
    """Average milliseconds for one prediction with Grad-CAM on a normal CPU."""
    model, class_names = load_model(name, torch.device("cpu"))
    image = Image.open(next(config.SAMPLES_DIR.glob("*.jpg")))
    predict(image, model, class_names)  # the first run is always slower, so don't count it
    start = time.perf_counter()
    for _ in range(runs):
        predict(image, model, class_names)
    return (time.perf_counter() - start) / runs * 1000


def save_confusion_matrix(name: str, actual, predicted, labels: list[str]) -> None:
    matrix = confusion_matrix(actual, predicted)
    share_of_class = matrix / matrix.sum(axis=1, keepdims=True)

    figure, axis = plt.subplots(figsize=(11, 10))
    axis.imshow(share_of_class, cmap=GREENS, vmin=0, vmax=1)
    for row, column in zip(*matrix.nonzero()):
        color = "white" if share_of_class[row, column] > 0.5 else "#191919"
        axis.text(column, row, matrix[row, column], ha="center", va="center", color=color, fontsize=9)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"{config.MODEL_NAMES[name]}: number of test images", loc="left")
    figure.savefig(config.OUTPUTS_DIR / f"confusion_matrix_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_class_scores(name: str, actual, predicted, labels: list[str]) -> None:
    """Save precision, recall and F1-score of each class, for the table on the website."""
    precision, recall, f1, photos = precision_recall_fscore_support(actual, predicted, zero_division=0)
    table = pd.DataFrame({"Condition": labels, "Precision": precision, "Recall": recall, "F1-score": f1, "Test photos": photos})
    table.to_csv(config.OUTPUTS_DIR / f"class_scores_{name}.csv", index=False)


def save_training_chart() -> None:
    """Save the validation accuracy of each trained model after every epoch."""
    files = {name: config.OUTPUTS_DIR / f"history_{name}.json" for name in MODEL_COLORS}
    files = {name: file for name, file in files.items() if file.exists()}
    if not files:
        return

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for name, file in files.items():
        history = pd.read_json(file)
        axis.plot(history["epoch"], history["val_accuracy"] * 100, color=MODEL_COLORS[name], marker="o", linewidth=2, label=config.MODEL_NAMES[name])
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation accuracy (%)")
    axis.set_title("Validation accuracy during training", loc="left")
    axis.grid(axis="y", color="#e7e7e7")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(config.OUTPUTS_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_gradcam_gallery(name: str) -> None:
    """Save every sample leaf next to its Grad-CAM heatmap."""
    model, class_names = load_model(name)
    samples = sorted(config.SAMPLES_DIR.glob("*.jpg"))
    figure, axes = plt.subplots(5, 6, figsize=(18, 17))
    for axis in axes.flat:
        axis.axis("off")
    for number, path in enumerate(samples):
        image = Image.open(path)
        result = predict(image, model, class_names)
        left, right = axes.flat[2 * number], axes.flat[2 * number + 1]
        left.imshow(image)
        left.set_title(display_name(path.stem), fontsize=10)
        right.imshow(draw_heatmap(image, result.heatmap))
        right.set_title(f"Predicted: {display_name(result.class_name)}\n{result.confidence:.1%}", fontsize=10)
    figure.tight_layout()
    figure.savefig(config.OUTPUTS_DIR / "gradcam_gallery.png", dpi=90)
    plt.close(figure)


def evaluate(name: str, test_images: pd.DataFrame) -> dict[str, float]:
    """Test one model, save its report and return its main scores."""
    model, class_names = load_model(name)
    labels = [display_name(class_name) for class_name in class_names]
    actual, predicted = predict_all(model, make_loader(test_images, class_names, training=False))

    report = classification_report(actual, predicted, target_names=labels, digits=4)
    (config.OUTPUTS_DIR / f"classification_report_{name}.txt").write_text(report)
    save_class_scores(name, actual, predicted, labels)
    save_confusion_matrix(name, actual, predicted, labels)

    # "macro" counts every class equally, so small classes matter as much as big ones.
    precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, average="macro")
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cpu_latency_ms": measure_latency(name),
    }


def main() -> None:
    test_images = split_images(find_images())["test"]
    trained = [name for name in config.EPOCHS if (config.MODELS_DIR / f"{name}.pt").exists()]
    results = {name: evaluate(name, test_images) for name in trained}
    (config.OUTPUTS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    save_training_chart()
    save_gradcam_gallery(config.APP_MODEL)

    print(f"Results on {len(test_images):,} test images")
    print(pd.DataFrame(results).T.round(4))


if __name__ == "__main__":
    main()
