"""Predicting one image, the heatmap and the advice. Uses the trained model."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import config
from dataset import test_transform
from diagnosis_pdf import make_pdf
from model import load_model
from predict import draw_heatmap, grad_cam, main, predict
from treatments import DISEASES, display_name, is_healthy

SAMPLES = sorted(config.SAMPLES_DIR.glob("*.jpg"))


class PredictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.class_names = load_model(config.APP_MODEL)

    def test_prediction_matches_the_full_model(self):
        """predict() runs the model in two halves. The answer must not change."""
        image = Image.open(SAMPLES[0]).convert("RGB")
        batch = test_transform(image).unsqueeze(0).to(config.DEVICE)
        with torch.no_grad():
            expected = self.model(batch).softmax(dim=1).max().item()
        self.assertAlmostEqual(predict(image, self.model, self.class_names).confidence, expected, places=4)

    def test_top_three_are_sorted(self):
        result = predict(Image.open(SAMPLES[0]), self.model, self.class_names)
        confidences = [confidence for _, confidence in result.top_classes]
        self.assertEqual(len(confidences), 3)
        self.assertEqual(confidences, sorted(confidences, reverse=True))
        self.assertLessEqual(sum(confidences), 1.0001)
        self.assertEqual(result.top_classes[0], (result.class_name, result.confidence))

    def test_any_image_type_and_shape_works(self):
        for mode, size in [("RGB", (640, 480)), ("RGBA", (100, 300)), ("L", (50, 50)), ("P", (1, 1))]:
            with self.subTest(mode):
                image = Image.new(mode, size)
                result = predict(image, self.model, self.class_names)
                self.assertTrue(np.all((result.heatmap >= 0) & (result.heatmap <= 1)))
                self.assertEqual(draw_heatmap(image, result.heatmap).size, size)

    def test_pdf_works_for_photos_of_any_shape(self):
        for size in [(256, 256), (1600, 300), (200, 1500)]:
            with self.subTest(size):
                photo = Image.new("RGB", size, "green")
                pdf = make_pdf(photo, predict(photo, self.model, self.class_names))
                self.assertTrue(pdf.startswith(b"%PDF"))
                self.assertEqual(pdf.count(b"/Type /Page\n"), 1, "the PDF must fit on one page")

    def test_terminal_command(self):
        output = io.StringIO()
        with patch("sys.argv", ["predict.py", str(config.SAMPLES_DIR / "Tomato_Late_blight.jpg")]):
            with contextlib.redirect_stdout(output):
                main()
        self.assertIn("Tomato - Late Blight", output.getvalue())
        self.assertIn("Suggested action", output.getvalue())


class HeatmapTest(unittest.TestCase):
    def test_grad_cam_finds_the_area_that_raised_the_score(self):
        features = torch.zeros(1, 2, 4, 4)
        features[0, 0, 1, 2] = 5.0  # this pattern raises the score
        features[0, 1, 3, 3] = 5.0  # this pattern lowers it
        features.requires_grad_()
        score = features[0, 0].sum() - features[0, 1].sum()
        heatmap = grad_cam(features, score)
        self.assertAlmostEqual(float(heatmap[1, 2]), 1.0, places=5)
        self.assertAlmostEqual(float(heatmap.sum()), 1.0, places=5)

    def test_hot_areas_are_red_and_cold_areas_are_blue(self):
        heatmap = np.zeros((4, 4), dtype=np.float32)
        heatmap[:, 2:] = 1
        picture = np.asarray(draw_heatmap(Image.new("RGB", (80, 80)), heatmap)).astype(int)
        red, blue = 0, 2
        self.assertGreater(picture[40, 75, red], picture[40, 75, blue])
        self.assertGreater(picture[40, 5, blue], picture[40, 5, red])


class TreatmentTest(unittest.TestCase):
    def test_every_class_has_complete_advice(self):
        self.assertEqual(len(DISEASES), 15)
        for class_name, disease in DISEASES.items():
            with self.subTest(class_name):
                self.assertTrue(disease["name"] and disease["about"] and disease["action"])
                self.assertGreaterEqual(len(disease["tips"]), 2)

    def test_names_are_readable_and_unique(self):
        names = {display_name(class_name) for class_name in DISEASES}
        self.assertEqual(len(names), 15)
        self.assertFalse(any("_" in name for name in names))

    def test_only_healthy_leaves_need_no_treatment(self):
        healthy = [name for name in DISEASES if is_healthy(name)]
        no_treatment = [name for name, disease in DISEASES.items() if disease["action"] == "No treatment needed."]
        self.assertEqual(len(healthy), 3)
        self.assertEqual(healthy, no_treatment)


if __name__ == "__main__":
    unittest.main()
