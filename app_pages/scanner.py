"""First page: check one leaf photo, or many at once."""

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from diagnosis_pdf import make_pdf
from predict import Prediction, draw_heatmap, predict
from treatments import DISEASES, display_name, is_healthy
from web.components import show_compare, show_hero
from web.data import get_dataset_summary, get_hero_scans, get_model, get_scores, sample_paths, trained_models

IMAGE_TYPES = ["jpg", "jpeg", "png"]


def open_image(file) -> Image.Image | None:
    """Open a photo the right way up, or return None if it is broken."""
    try:
        return ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None


def choose_sample() -> None:
    st.session_state.source = "Sample"


def choose_photo():
    """Let the user upload a photo, take one, or pick a sample."""
    source = st.segmented_control(
        "Where is your photo?", ["Upload", "Camera", "Sample"], default="Upload", required=True, key="source"
    )
    if source == "Camera":
        return st.camera_input("Take a photo of one leaf", key="camera")
    if source == "Sample":
        return st.selectbox(
            "Pick a sample leaf", sample_paths(), format_func=lambda path: display_name(path.stem), key="sample"
        )
    return st.file_uploader("Upload a photo of one leaf", type=IMAGE_TYPES, key="upload")


def show_result(image: Image.Image, result: Prediction) -> None:
    disease = DISEASES[result.class_name]
    healthy = is_healthy(result.class_name)
    photo_column, text_column = st.columns(2, gap="large")

    with photo_column.container(key="result_photo"):
        show_compare(
            image,
            draw_heatmap(image, result.heatmap),
            description=f"Heatmap of the areas that led to {disease['name']}",
        )
        st.caption("Drag the line. Red areas mattered most for the answer.")

    with text_column.container(key="result_text"):
        if result.confidence < config.LOW_CONFIDENCE:
            st.warning(
                "The result may be wrong. Try a sharp, well-lit photo of a single leaf on a plain background.",
                title="The model is not sure",
            )
        st.header(disease["name"])
        if not healthy:
            st.badge(f"Cause: {disease['cause']}", icon=":material/coronavirus:", color="orange")
        st.progress(result.confidence, text=f"Confidence: {result.confidence:.1%}")
        st.write(disease["about"])

    with text_column.container(key="result_action"):
        show_action = st.success if healthy else st.error
        show_action(disease["action"], title="What to do now")
        st.markdown("\n".join(f"- {tip}" for tip in disease["tips"]))
        with st.expander("What else could it be?"):
            for class_name, confidence in result.top_classes[1:]:
                st.progress(confidence, text=f"{display_name(class_name)}: {confidence:.1%}")
        st.download_button(
            "Save as PDF",
            make_pdf(image, result),
            "leaf_check.pdf",
            "application/pdf",
            icon=":material/download:",
            on_click="ignore",
            key="save_pdf",
        )


def show_steps() -> None:
    steps = [
        (":material/photo_camera:", "Take a photo", "One leaf, in good light, on a plain background."),
        (":material/center_focus_strong:", "See the disease", "The answer comes with a heatmap of where the model looked."),
        (":material/healing:", "Treat the plant", "Get a clear action and tips to stop it coming back."),
    ]
    for number, (column, (icon, title, text)) in enumerate(zip(st.columns(3), steps)):
        with column.container(border=True, height="stretch", key=f"card_step_{number}"):
            st.subheader(title, icon=icon)
            st.write(text)


def check_many_photos(model, class_names: list[str]) -> None:
    files = st.file_uploader(
        "Upload several leaf photos", type=IMAGE_TYPES, accept_multiple_files=True, key="many"
    )
    rows = []
    for file in files:
        image = open_image(file)
        if image is None:
            rows.append({"Photo": file.name, "Result": "Could not be opened"})
            continue
        result = predict(image, model, class_names)
        disease = DISEASES[result.class_name]
        rows.append({
            "Photo": file.name,
            "Result": disease["name"],
            "Confidence": f"{result.confidence:.1%}",
            "What to do": disease["action"],
        })
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, alt="Result and action for each uploaded photo")
        st.download_button(
            "Download as CSV", table.to_csv(index=False), "leaf_results.csv", "text/csv", icon=":material/download:"
        )


scores = get_scores()[config.APP_MODEL]
summary = get_dataset_summary()
show_hero(
    scans=get_hero_scans(),
    numbers=[
        {"label": "of test photos correct", "value": scores["accuracy"] * 100, "decimals": 1, "unit": "%"},
        {"label": "leaf conditions known", "value": len(summary["classes"]), "decimals": 0, "unit": ""},
        {"label": "photos in the dataset", "value": sum(summary["classes"].values()), "decimals": 0, "unit": ""},
        {"label": "plants: pepper, potato, tomato", "value": 3, "decimals": 0, "unit": ""},
    ],
    on_sample_click=choose_sample,
)

with st.container(border=True, key="scanner"):
    st.header("Check a leaf")
    photo_column, model_column = st.columns([3, 1], gap="large")
    with model_column:
        model_name = st.selectbox(
            "Model",
            trained_models(),
            format_func=config.MODEL_NAMES.get,
            key="model",
            help="EfficientNet-B0 is the more accurate one.",
        )
    with photo_column:
        photo = choose_photo()

model, class_names = get_model(model_name)
if photo is None:
    show_steps()
else:
    leaf_image = open_image(photo)
    if leaf_image is None:
        st.error("This file could not be opened. Please try another JPG or PNG photo.")
    else:
        show_result(leaf_image, predict(leaf_image, model, class_names))

with st.expander("Check many photos at once", icon=":material/photo_library:"):
    check_many_photos(model, class_names)

st.caption(
    "This is general guidance. Follow the product label and ask a local expert before using chemicals. "
    "The model only knows bell pepper, potato and tomato leaves."
)
