"""The two animated parts of the website that Streamlit does not have itself."""

import base64
import io
from pathlib import Path

import streamlit as st
from PIL import Image

WEB_DIR = Path(__file__).parent


def _load_component(name: str):
    """Build a component from its HTML, CSS and JavaScript file."""
    html, css, js = ((WEB_DIR / f"{name}.{kind}").read_text(encoding="utf-8") for kind in ["html", "css", "js"])
    return st.components.v2.component(f"leaf_{name}", html=html, css=css, js=js)


_hero = _load_component("hero")
_compare = _load_component("compare")


def image_to_url(image: Image.Image, max_size: int = 900) -> str:
    """Turn an image into text that a web page can show directly."""
    small = image.convert("RGB")
    small.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def show_hero(scans: list[dict], numbers: list[dict], on_sample_click) -> None:
    """The big animated panel. `scans` are real predictions, `numbers` count up."""
    _hero(data={"scans": scans, "numbers": numbers}, key="hero", on_sample_change=on_sample_click)


def show_compare(photo: Image.Image, heatmap: Image.Image, description: str) -> None:
    """The photo and its heatmap with a line to drag between them."""
    _compare(
        data={"photo": image_to_url(photo), "heatmap": image_to_url(heatmap), "description": description},
        key="compare",
    )
