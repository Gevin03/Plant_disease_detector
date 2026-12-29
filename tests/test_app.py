"""The website, tested without a browser."""

import io
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

import config
from model import load_model
from predict import predict
from treatments import DISEASES, crop_name, is_healthy


def sample_bytes(class_name: str) -> bytes:
    return (config.SAMPLES_DIR / f"{class_name}.jpg").read_bytes()


def open_website() -> AppTest:
    return AppTest.from_file(str(config.PROJECT_DIR / "app.py"), default_timeout=90).run()


class ScannerPageTest(unittest.TestCase):
    def setUp(self):
        self.app = open_website()

    def upload(self, name: str, content: bytes) -> None:
        self.app.file_uploader(key="upload").upload(name, content).run()
        self.assertFalse(self.app.exception)

    def test_starts_with_the_three_steps(self):
        self.assertFalse(self.app.exception)
        self.assertEqual([title.value for title in self.app.header], ["Check a leaf"])
        self.assertEqual(
            [title.value for title in self.app.subheader], ["Take a photo", "See the disease", "Treat the plant"]
        )

    def test_upload_shows_disease_confidence_and_action(self):
        self.upload("leaf.jpg", sample_bytes("Tomato_Late_blight"))
        self.assertEqual(self.app.header[1].value, "Tomato - Late Blight")
        self.assertIn("Confidence:", self.app.progress[0].text)
        self.assertIn("fungicide", self.app.error[0].value)
        self.assertEqual(self.app.download_button(key="save_pdf").label, "Save as PDF")

    def test_png_upload_works(self):
        png = io.BytesIO()
        Image.open(config.SAMPLES_DIR / "Potato___Early_blight.jpg").convert("RGBA").save(png, "PNG")
        self.upload("leaf.png", png.getvalue())
        self.assertEqual(self.app.header[1].value, "Potato - Early Blight")

    def test_healthy_leaf_shows_good_news(self):
        self.upload("leaf.jpg", sample_bytes("Tomato_healthy"))
        self.assertEqual(self.app.success[0].value, "No treatment needed.")
        self.assertFalse(self.app.error)

    def test_broken_files_show_a_message(self):
        half_a_photo = sample_bytes("Tomato_healthy")[:3000]
        for content in [b"not an image", half_a_photo]:
            with self.subTest(content[:12]):
                self.setUp()
                self.upload("leaf.jpg", content)
                self.assertIn("could not be opened", self.app.error[0].value)
                self.assertEqual(len(self.app.header), 1)

    def test_camera_photo_works(self):
        self.app.segmented_control(key="source").set_value("Camera").run()
        self.app.camera_input(key="camera").upload("photo.jpg", sample_bytes("Tomato_Leaf_Mold")).run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.header[1].value, "Tomato - Leaf Mold")

    def test_every_sample_shows_its_advice(self):
        self.app.segmented_control(key="source").set_value("Sample").run()
        for path in sorted(config.SAMPLES_DIR.glob("*.jpg")):
            with self.subTest(path.stem):
                self.app.selectbox(key="sample").set_value(path).run()
                self.assertFalse(self.app.exception)
                self.assertEqual(self.app.header[1].value, DISEASES[path.stem]["name"])
                alerts = self.app.success if is_healthy(path.stem) else self.app.error
                self.assertEqual(alerts[0].value, DISEASES[path.stem]["action"])

    def test_every_model_can_be_chosen(self):
        self.app.segmented_control(key="source").set_value("Sample").run()
        for name in config.MODEL_NAMES:
            with self.subTest(name):
                self.app.selectbox(key="model").set_value(name).run()
                self.assertFalse(self.app.exception)
                self.assertEqual(len(self.app.header), 2)

    def test_warning_only_when_the_model_is_not_sure(self):
        with patch.object(config, "LOW_CONFIDENCE", 0.0):
            self.upload("leaf.jpg", sample_bytes("Tomato_Late_blight"))
            self.assertFalse(self.app.warning)
        with patch.object(config, "LOW_CONFIDENCE", 1.1):
            self.app.run()
            self.assertIn("may be wrong", self.app.warning[0].value)

    def test_sideways_phone_photo_is_turned_upright(self):
        photo = io.BytesIO()
        exif = Image.Exif()
        exif[0x0112] = 6  # "rotate me 90 degrees"
        Image.new("RGB", (300, 200), "green").save(photo, "JPEG", exif=exif)
        with patch("predict.predict", wraps=predict) as watched_predict:
            self.upload("leaf.jpg", photo.getvalue())
        image = watched_predict.call_args.args[0]
        self.assertEqual(image.size, (200, 300))

    def test_many_photos_give_one_row_each(self):
        uploader = self.app.file_uploader(key="many")
        uploader.upload("good.jpg", sample_bytes("Tomato_Late_blight")).upload("bad.jpg", b"not an image").run()
        self.assertFalse(self.app.exception)
        table = self.app.dataframe[0].value
        self.assertEqual(table["Photo"].tolist(), ["good.jpg", "bad.jpg"])
        self.assertEqual(table["Result"].tolist(), ["Tomato - Late Blight", "Could not be opened"])


class OtherPagesTest(unittest.TestCase):
    def open_page(self, name: str) -> AppTest:
        app = open_website().switch_page(f"app_pages/{name}.py").run()
        self.assertFalse(app.exception)
        return app

    def test_guide_shows_all_conditions(self):
        app = self.open_page("disease_guide")
        self.assertEqual({card.value for card in app.subheader}, {disease["name"] for disease in DISEASES.values()})

    def test_guide_search_and_plant_filter(self):
        app = self.open_page("disease_guide")
        app.text_input(key="search").set_value("  BLIGHT ").run()
        self.assertEqual(len(app.subheader), 4)
        app.pills(key="crops").set_value(["Potato"]).run()
        self.assertEqual({card.value for card in app.subheader}, {"Potato - Early Blight", "Potato - Late Blight"})
        app.text_input(key="search").set_value("banana").run()
        self.assertEqual(len(app.subheader), 0)
        self.assertIn("Nothing matches", app.info[0].value)

    def test_results_show_scores_and_both_charts(self):
        app = self.open_page("results")
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(len(app.echarts_chart), 2)
        self.assertEqual(len(app.dataframe[0].value), 15)
        app.segmented_control(key="matrix").set_value("baseline").run()
        self.assertFalse(app.exception)

    def test_fifteen_tests_all_pass(self):
        app = self.open_page("fifteen_tests")
        self.assertIn("15 of 15 tests passed", app.success[0].value)
        app.button(key="run_tests").click().run()
        self.assertFalse(app.exception)

    def test_failed_tests_are_shown(self):
        photo = Image.open(config.SAMPLES_DIR / "Tomato_healthy.jpg")
        same_answer = predict(photo, *load_model(config.APP_MODEL))
        with patch("predict.predict", return_value=same_answer):
            app = self.open_page("fifteen_tests")
        self.assertIn("1 of 15 tests passed", app.warning[0].value)

    def test_about_page_explains_the_project(self):
        app = self.open_page("about")
        self.assertIn("Who it helps", [title.value for title in app.subheader])

    def test_training_data_shows_counts_and_new_versions(self):
        app = self.open_page("training_data")
        self.assertEqual(app.metric[0].value, "20,638")
        app.button(key="augment_again").click().run()
        self.assertFalse(app.exception)

    def test_crop_names(self):
        self.assertEqual({crop_name(name) for name in DISEASES}, {"Bell Pepper", "Potato", "Tomato"})


if __name__ == "__main__":
    unittest.main()
