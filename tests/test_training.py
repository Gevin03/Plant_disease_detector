"""Building, training, saving and scoring the models."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import config
from evaluate import predict_all, save_class_scores, save_confusion_matrix, save_training_chart
from model import build_model, load_model, save_model
from train import main, make_loss, measure_accuracy, train


def make_easy_loader() -> DataLoader:
    """Dark images are class 0 and bright images are class 1."""
    labels = torch.tensor([0, 1] * 16)
    images = torch.randn(32, 3, 32, 32) * 0.1 + (labels * 2.0 - 1).view(-1, 1, 1, 1)
    dataset = TensorDataset(images, labels)
    dataset.labels = labels.tolist()
    return DataLoader(dataset, batch_size=8)


class TemporaryFoldersTest(unittest.TestCase):
    """Sends all saved files to a temporary folder, so the real models stay safe."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for setting in ["MODELS_DIR", "OUTPUTS_DIR"]:
            patcher = patch.object(config, setting, self.folder)
            patcher.start()
            self.addCleanup(patcher.stop)


class ModelTest(TemporaryFoldersTest):
    def test_models_give_one_score_per_class(self):
        for name in config.EPOCHS:
            with self.subTest(name):
                scores = build_model(name, num_classes=15)(torch.zeros(2, 3, 224, 224))
                self.assertEqual(scores.shape, (2, 15))

    def test_unknown_model_is_refused(self):
        with self.assertRaises(ValueError):
            build_model("unknown", num_classes=15)

    def test_loaded_model_equals_the_saved_one(self):
        images = torch.randn(2, 3, 64, 64)
        for name in config.EPOCHS:
            with self.subTest(name):
                model = build_model(name, num_classes=3).eval()
                save_model(model, name, ["a", "b", "c"])
                loaded, class_names = load_model(name, torch.device("cpu"))
                self.assertEqual(class_names, ["a", "b", "c"])
                self.assertFalse(loaded.training)
                torch.testing.assert_close(loaded(images), model(images))


class TrainTest(TemporaryFoldersTest):
    def test_rare_classes_get_a_higher_weight(self):
        weights = make_loss([0, 0, 0, 1]).weight.tolist()
        self.assertAlmostEqual(weights[1] / weights[0], 3, places=4)

    def test_training_learns_and_saves(self):
        torch.manual_seed(0)
        loader = make_easy_loader()
        with patch.dict(config.EPOCHS, {"baseline": 4}):
            train("baseline", loader, loader, ["dark", "bright"])

        history = json.loads((self.folder / "history_baseline.json").read_text())
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])

        model, class_names = load_model("baseline")
        self.assertEqual(class_names, ["dark", "bright"])
        best = max(row["val_accuracy"] for row in history)
        self.assertGreater(best, 0.9)
        self.assertAlmostEqual(measure_accuracy(model, loader), best)

    def test_wrong_model_name_shows_an_error(self):
        with patch("sys.argv", ["train.py", "unknown"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            main()


class EvaluateTest(TemporaryFoldersTest):
    def test_predict_all_keeps_the_order(self):
        class AlwaysClassOne(torch.nn.Module):
            def forward(self, images):
                return torch.tensor([[0.0, 1.0]]).repeat(len(images), 1)

        actual, predicted = predict_all(AlwaysClassOne(), make_easy_loader())
        self.assertEqual(actual, [0, 1] * 16)
        self.assertEqual(predicted, [1] * 32)

    def test_confusion_matrix_is_saved(self):
        save_confusion_matrix("baseline", [0, 1, 1], [0, 1, 0], ["a", "b"])
        self.assertTrue((self.folder / "confusion_matrix_baseline.png").exists())

    def test_class_scores_are_saved(self):
        save_class_scores("baseline", [0, 0, 1, 1], [0, 0, 1, 0], ["a", "b"])
        table = pd.read_csv(self.folder / "class_scores_baseline.csv")
        self.assertEqual(table["Condition"].tolist(), ["a", "b"])
        self.assertEqual(table["Recall"].tolist(), [1.0, 0.5])
        self.assertEqual(table["Test photos"].tolist(), [2, 2])

    def test_training_chart_needs_a_history(self):
        chart = self.folder / "training_curves.png"
        save_training_chart()
        self.assertFalse(chart.exists())

        history = [{"epoch": 1, "train_loss": 1.0, "val_accuracy": 0.9}]
        (self.folder / "history_baseline.json").write_text(json.dumps(history))
        save_training_chart()
        self.assertTrue(chart.exists())


if __name__ == "__main__":
    unittest.main()
