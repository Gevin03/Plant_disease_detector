"""Loads the models, scores and sample leaves. Everything is loaded once and then remembered."""

import json

import pandas as pd
import streamlit as st
from PIL import Image

import config
from model import load_model
from predict import draw_heatmap, predict
from treatments import display_name
from web.components import image_to_url

HERO_SAMPLES = [
    "Tomato_Late_blight",
    "Potato___Early_blight",
    "Pepper__bell___Bacterial_spot",
    "Tomato_Septoria_leaf_spot",
]

get_model = st.cache_resource(load_model)


def trained_models() -> list[str]:
    return [name for name in config.MODEL_NAMES if (config.MODELS_DIR / f"{name}.pt").exists()]


def sample_paths() -> list:
    return sorted(config.SAMPLES_DIR.glob("*.jpg"), key=lambda path: display_name(path.stem))


@st.cache_data
def get_scores() -> dict[str, dict[str, float]]:
    return json.loads((config.OUTPUTS_DIR / "results.json").read_text())


@st.cache_data
def get_class_scores(model_name: str) -> pd.DataFrame:
    """Scores of each condition in percent."""
    table = pd.read_csv(config.OUTPUTS_DIR / f"class_scores_{model_name}.csv")
    score_columns = ["Precision", "Recall", "F1-score"]
    table[score_columns] *= 100
    return table


@st.cache_data
def get_dataset_summary() -> dict:
    return json.loads((config.OUTPUTS_DIR / "dataset_summary.json").read_text())


@st.cache_data
def get_training_history() -> pd.DataFrame:
    """Validation accuracy per epoch, with one column per model."""
    columns = {}
    for name, label in config.MODEL_NAMES.items():
        file = config.OUTPUTS_DIR / f"history_{name}.json"
        if file.exists():
            history = json.loads(file.read_text())
            columns[label] = {row["epoch"]: round(row["val_accuracy"] * 100, 2) for row in history}
    return pd.DataFrame(columns).rename_axis("Epoch").reset_index()


@st.cache_data(show_spinner=False)
def get_hero_scans() -> list[dict]:
    """Real predictions for a few sample leaves, shown in the hero panel."""
    model, class_names = get_model(config.APP_MODEL)
    scans = []
    for class_name in HERO_SAMPLES:
        photo = Image.open(config.SAMPLES_DIR / f"{class_name}.jpg")
        result = predict(photo, model, class_names)
        scans.append({
            "photo": image_to_url(photo),
            "heatmap": image_to_url(draw_heatmap(photo, result.heatmap)),
            "name": display_name(result.class_name),
            "confidence": f"{result.confidence:.1%} sure",
        })
    return scans
