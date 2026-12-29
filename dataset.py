"""Step 1: find the leaf images, split them, and prepare them for the models.

Run `python dataset.py` to check the dataset and create the preview images.
"""

import json
import re
import shutil

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config
from treatments import display_name

# The averages PyTorch's pre-trained models expect, for pixels scaled to 0-1.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

resize = transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE))

augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomAffine(degrees=25, scale=(0.9, 1.2)),  # rotation and zoom
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
])

to_normalized_tensor = transforms.Compose([
    transforms.ToTensor(),  # scales pixels to 0-1
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_transform = transforms.Compose([resize, augment, to_normalized_tensor])
test_transform = transforms.Compose([resize, to_normalized_tensor])


def find_images() -> pd.DataFrame:
    """List every image with its class name and the leaf it shows."""
    rows = []
    for class_dir in sorted(config.DATASET_DIR.iterdir()):
        # The download contains a second copy of the dataset inside itself. Skip it.
        if not class_dir.is_dir() or class_dir.name == "PlantVillage":
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in config.IMAGE_EXTENSIONS:
                leaf = f"{class_dir.name}/{leaf_id(path.stem)}"
                rows.append({"path": str(path), "class_name": class_dir.name, "leaf": leaf})
    return pd.DataFrame(rows)


def leaf_id(file_stem: str) -> str:
    """Return the leaf's name without the photo number.

    Some leaves were photographed several times:
    "...___GHLB2 Leaf 121.1" and "...___GHLB2 Leaf 121.2" are both "GHLB2 Leaf 121".
    """
    photo_name = file_stem.split("___")[-1]
    return re.sub(r"\.\d+$", "", photo_name)


def split_images(images: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split into 70% train, 15% validation and 15% test.

    Whole leaves are split, not photos, so the model is never tested on a leaf
    it saw in training. Each split keeps the same mix of classes.
    """
    leaves = images[["leaf", "class_name"]].drop_duplicates()
    train_leaves, other_leaves = train_test_split(
        leaves, test_size=0.30, stratify=leaves["class_name"], random_state=config.SEED
    )
    val_leaves, test_leaves = train_test_split(
        other_leaves, test_size=0.50, stratify=other_leaves["class_name"], random_state=config.SEED
    )
    return {
        "train": images[images["leaf"].isin(train_leaves["leaf"])],
        "val": images[images["leaf"].isin(val_leaves["leaf"])],
        "test": images[images["leaf"].isin(test_leaves["leaf"])],
    }


class LeafDataset(Dataset):
    """Gives PyTorch one (image, class number) pair at a time."""

    def __init__(self, images: pd.DataFrame, class_names: list[str], transform):
        self.paths = images["path"].tolist()
        self.labels = [class_names.index(name) for name in images["class_name"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), self.labels[index]


def make_loader(images: pd.DataFrame, class_names: list[str], training: bool) -> DataLoader:
    """Create a loader. Only training images are shuffled and augmented."""
    transform = train_transform if training else test_transform
    workers = config.NUM_WORKERS if training else 0
    return DataLoader(
        LeafDataset(images, class_names, transform),
        batch_size=config.BATCH_SIZE,
        shuffle=training,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=config.DEVICE.type == "cuda",
    )


def save_class_chart(images: pd.DataFrame) -> None:
    """Save a bar chart with the number of images in each class."""
    counts = images["class_name"].map(display_name).value_counts().sort_values()
    figure, axis = plt.subplots(figsize=(9, 6))
    bars = axis.barh(counts.index, counts.values, color="#1a8a54", height=0.65)
    axis.bar_label(bars, fmt="{:,.0f}", padding=4, color="#666666")
    axis.set_title(f"{len(images):,} leaf images in {len(counts)} classes", loc="left")
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.set_xticks([])
    figure.savefig(config.OUTPUTS_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_summary(images: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> None:
    """Save the image counts, so the website can show them without the dataset."""
    summary = {
        "classes": images["class_name"].value_counts().to_dict(),
        "splits": {name: len(split) for name, split in splits.items()},
    }
    (config.OUTPUTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))


def save_augmentation_preview(image_path: str) -> None:
    """Save one original leaf next to five augmented versions of it."""
    original = resize(Image.open(image_path).convert("RGB"))
    versions = [original] + [augment(original) for _ in range(5)]
    figure, axes = plt.subplots(1, 6, figsize=(15, 3))
    for number, (axis, image) in enumerate(zip(axes, versions)):
        axis.imshow(image)
        axis.set_title("Original" if number == 0 else f"Augmented {number}")
        axis.axis("off")
    figure.savefig(config.OUTPUTS_DIR / "augmentation.png", dpi=120, bbox_inches="tight")
    plt.close(figure)


def save_samples(test_images: pd.DataFrame) -> None:
    """Copy one test image per class, so the app has examples to try."""
    for class_name, group in test_images.groupby("class_name"):
        shutil.copy(group["path"].iloc[0], config.SAMPLES_DIR / f"{class_name}.jpg")


def main() -> None:
    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    config.SAMPLES_DIR.mkdir(exist_ok=True)
    torch.manual_seed(config.SEED)

    images = find_images()
    splits = split_images(images)
    print(f"Found {len(images):,} images in {images['class_name'].nunique()} classes")
    for name, split in splits.items():
        print(f"  {name:5} {len(split):6,} images")

    save_summary(images, splits)
    save_class_chart(images)
    save_augmentation_preview(splits["train"]["path"].iloc[0])
    save_samples(splits["test"])
    print(f"Saved charts to {config.OUTPUTS_DIR.name}/ and samples to {config.SAMPLES_DIR.name}/")


if __name__ == "__main__":
    main()
