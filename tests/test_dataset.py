"""Finding, splitting and preparing the images."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch
from PIL import Image

import config
from dataset import LeafDataset, augment, find_images, leaf_id, make_loader, split_images, test_transform


def make_image_table(leaves_per_class: int = 40, photos_per_leaf: int = 2) -> pd.DataFrame:
    """A small made-up dataset, so these tests do not need the real one."""
    return pd.DataFrame([
        {"path": f"{name}/{leaf}.{photo}.jpg", "class_name": name, "leaf": f"{name}/{leaf}"}
        for name in ["early", "healthy", "late"]
        for leaf in range(leaves_per_class)
        for photo in range(photos_per_leaf)
    ])


class LeafIdTest(unittest.TestCase):
    def test_photo_number_is_removed(self):
        self.assertEqual(leaf_id("abc___GHLB2 Leaf 121.1"), "GHLB2 Leaf 121")
        self.assertEqual(leaf_id("xyz___GHLB2 Leaf 121"), "GHLB2 Leaf 121")

    def test_other_numbers_are_kept(self):
        self.assertEqual(leaf_id("abc___JR_B.Spot 8964"), "JR_B.Spot 8964")


class FindImagesTest(unittest.TestCase):
    def test_skips_the_copy_and_files_that_are_not_images(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["Tomato_healthy/a___Leaf 1.JPG", "Tomato_healthy/notes.txt", "PlantVillage/copy.jpg"]:
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).touch()
            with patch.object(config, "DATASET_DIR", root):
                images = find_images()
        self.assertEqual(images["leaf"].tolist(), ["Tomato_healthy/Leaf 1"])


class SplitTest(unittest.TestCase):
    def check_split(self, images: pd.DataFrame):
        splits = split_images(images)
        train, val, test = (set(splits[name]["leaf"]) for name in ["train", "val", "test"])
        self.assertFalse(train & val or train & test or val & test, "a leaf is in two splits")
        self.assertEqual(sum(len(split) for split in splits.values()), len(images))
        self.assertAlmostEqual(len(splits["train"]) / len(images), 0.70, delta=0.02)
        for split in splits.values():
            self.assertEqual(set(split["class_name"]), set(images["class_name"]))

    def test_made_up_dataset(self):
        self.check_split(make_image_table())

    @unittest.skipUnless(config.DATASET_DIR.exists(), "dataset not downloaded")
    def test_real_dataset(self):
        images = find_images()
        self.assertEqual(len(images), 20638)
        self.assertEqual(images["class_name"].nunique(), 15)
        self.check_split(images)

    def test_split_is_the_same_every_time(self):
        images = make_image_table()
        self.assertTrue(split_images(images)["test"].equals(split_images(images)["test"]))


class TransformTest(unittest.TestCase):
    def test_pixels_are_resized_and_normalized(self):
        white = test_transform(Image.new("RGB", (640, 480), "white"))
        self.assertEqual(white.shape, (3, 224, 224))
        expected = [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]
        for channel, value in zip(white, expected):
            self.assertAlmostEqual(channel.mean().item(), value, places=3)

    def test_augmentation_changes_the_image_but_not_its_size(self):
        torch.manual_seed(0)
        image = Image.open(next(config.SAMPLES_DIR.glob("*.jpg")))
        changed = augment(image)
        self.assertEqual(changed.size, image.size)
        self.assertNotEqual(changed.tobytes(), image.tobytes())


class LoaderTest(unittest.TestCase):
    def setUp(self):
        paths = sorted(config.SAMPLES_DIR.glob("*.jpg"))[:4]
        self.images = pd.DataFrame({"path": map(str, paths), "class_name": [path.stem for path in paths]})
        self.class_names = sorted(self.images["class_name"])

    def test_dataset_gives_image_and_class_number(self):
        dataset = LeafDataset(self.images, self.class_names, test_transform)
        image, label = dataset[2]
        self.assertEqual(len(dataset), 4)
        self.assertEqual(image.shape, (3, 224, 224))
        self.assertEqual(self.class_names[label], self.images["class_name"][2])

    def test_loader_works_without_worker_processes(self):
        with patch.object(config, "NUM_WORKERS", 0):
            for training in [True, False]:
                images, labels = next(iter(make_loader(self.images, self.class_names, training)))
                self.assertEqual(images.shape, (4, 3, 224, 224))
                self.assertEqual(sorted(labels.tolist()), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
