"""Fifth page: the photos the models learned from."""

import pandas as pd
import streamlit as st
from PIL import Image

from dataset import augment, resize
from treatments import crop_name, display_name
from web.data import get_dataset_summary, sample_paths

VERSIONS = 5

summary = get_dataset_summary()
classes, splits = summary["classes"], summary["splits"]

st.title("Training data")
st.write("The photos come from the PlantVillage dataset on Kaggle.")

numbers = {
    "Photos": f"{sum(classes.values()):,}",
    "Conditions": len(classes),
    "Plants": len({crop_name(name) for name in classes}),
    "Photo size": "224 x 224",
}
for number, (column, (label, value)) in enumerate(zip(st.columns(4), numbers.items())):
    with column.container(border=True, key=f"card_number_{number}"):
        st.metric(label, value)

count_column, split_column = st.columns([2, 1], gap="large")
with count_column.container(key="section_counts"):
    st.subheader("Photos of each condition")
    counts = pd.DataFrame({"Condition": map(display_name, classes), "Photos": classes.values()})
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 0, "right": 48, "top": 8, "bottom": 8, "containLabel": True},
            "dataset": {"source": counts.sort_values("Photos")},
            "xAxis": {"type": "value", "show": False},
            "yAxis": {"type": "category", "axisTick": {"show": False}},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Photos", "y": "Condition"},
                    "itemStyle": {"color": "#1a8a54", "borderRadius": [0, 4, 4, 0]},
                    "label": {"show": True, "position": "right"},
                    "barMaxWidth": 18,
                }
            ],
        },
        height=480,
        alt="Yellow leaf curl virus has the most photos and healthy potato the fewest",
    )

with split_column.container(key="section_splits"):
    st.subheader("How they were used")
    total = sum(splits.values())
    uses = {"train": "Teaching the model", "val": "Choosing the best version", "test": "The final test"}
    for name, use in uses.items():
        st.progress(splits[name] / total, text=f"{use}: {splits[name]:,} photos")
    st.write(
        "Some leaves were photographed several times. All photos of one leaf stay in the same group, "
        "so the final test is fair."
    )

with st.container(key="section_augment"):
    st.subheader("See how photos are changed for training")
    st.write("Turning, zooming and changing the light teaches the model to handle different photos.")
    path = st.selectbox(
        "Leaf", sample_paths(), format_func=lambda path: display_name(path.stem), key="augment_leaf"
    )
    st.button("Make new versions", icon=":material/refresh:", type="primary", key="augment_again")
    original = resize(Image.open(path).convert("RGB"))
    images = [original] + [augment(original) for _ in range(VERSIONS)]
    for number, (column, image) in enumerate(zip(st.columns(VERSIONS + 1), images)):
        caption = f"Version {number}" if number else "Original"
        column.image(image, caption=caption, width="stretch", alt=f"{caption} of {display_name(path.stem)}")
