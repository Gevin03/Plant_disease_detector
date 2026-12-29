"""The 15 test cases: the model must recognise one unseen leaf of every condition.

python -m unittest -v tests.test_15_conditions
"""

import unittest

from PIL import Image

import config
from model import load_model
from predict import predict
from treatments import DISEASES


class FifteenConditionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.class_names = load_model(config.APP_MODEL)

    def check(self, class_name: str) -> None:
        photo = Image.open(config.SAMPLES_DIR / f"{class_name}.jpg")
        result = predict(photo, self.model, self.class_names)
        self.assertEqual(result.class_name, class_name)
        self.assertGreater(result.confidence, config.LOW_CONFIDENCE)

    def test_01_bell_pepper_bacterial_spot(self):
        self.check("Pepper__bell___Bacterial_spot")

    def test_02_bell_pepper_healthy(self):
        self.check("Pepper__bell___healthy")

    def test_03_potato_early_blight(self):
        self.check("Potato___Early_blight")

    def test_04_potato_late_blight(self):
        self.check("Potato___Late_blight")

    def test_05_potato_healthy(self):
        self.check("Potato___healthy")

    def test_06_tomato_bacterial_spot(self):
        self.check("Tomato_Bacterial_spot")

    def test_07_tomato_early_blight(self):
        self.check("Tomato_Early_blight")

    def test_08_tomato_late_blight(self):
        self.check("Tomato_Late_blight")

    def test_09_tomato_leaf_mold(self):
        self.check("Tomato_Leaf_Mold")

    def test_10_tomato_septoria_leaf_spot(self):
        self.check("Tomato_Septoria_leaf_spot")

    def test_11_tomato_spider_mites(self):
        self.check("Tomato_Spider_mites_Two_spotted_spider_mite")

    def test_12_tomato_target_spot(self):
        self.check("Tomato__Target_Spot")

    def test_13_tomato_yellow_leaf_curl_virus(self):
        self.check("Tomato__Tomato_YellowLeaf__Curl_Virus")

    def test_14_tomato_mosaic_virus(self):
        self.check("Tomato__Tomato_mosaic_virus")

    def test_15_tomato_healthy(self):
        self.check("Tomato_healthy")


class SamplesTest(unittest.TestCase):
    def test_there_is_a_sample_for_every_condition(self):
        self.assertEqual({path.stem for path in config.SAMPLES_DIR.glob("*.jpg")}, set(DISEASES))


if __name__ == "__main__":
    unittest.main()
