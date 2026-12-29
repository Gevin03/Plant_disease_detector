"""Second page: look up every condition the model knows."""

import streamlit as st

from treatments import DISEASES, crop_name, is_healthy
from web.data import sample_paths

CARDS_PER_ROW = 3


def matches(class_name: str, search: str, crops: list[str]) -> bool:
    disease = DISEASES[class_name]
    text = " ".join([disease["name"], disease["cause"], disease["about"], disease["action"]]).lower()
    return search.strip().lower() in text and (not crops or crop_name(class_name) in crops)


def show_card(path) -> None:
    disease = DISEASES[path.stem]
    healthy = is_healthy(path.stem)
    with st.container(border=True, height="stretch", key=f"card_{path.stem}"):
        st.image(path, width="stretch", alt=f"Leaf with {disease['name']}")
        st.subheader(disease["name"])
        st.badge(
            disease["cause"],
            icon=":material/check:" if healthy else ":material/coronavirus:",
            color="green" if healthy else "orange",
        )
        st.write(disease["about"])
        with st.expander("What to do"):
            st.write(disease["action"])
            st.markdown("\n".join(f"- {tip}" for tip in disease["tips"]))


st.title("Disease guide")
st.write("Look up any of the 15 leaf conditions the model knows.")

search_column, crop_column = st.columns(2, vertical_alignment="bottom")
search = search_column.text_input("Search", placeholder="Try blight, virus or whiteflies", key="search")
crops = crop_column.pills("Plant", ["Bell Pepper", "Potato", "Tomato"], selection_mode="multi", key="crops")

found = [path for path in sample_paths() if matches(path.stem, search, crops)]
st.caption(f"Showing {len(found)} of {len(DISEASES)}")
if not found:
    st.info("Nothing matches. Try a shorter word or remove the plant filter.")

for start in range(0, len(found), CARDS_PER_ROW):
    for column, path in zip(st.columns(CARDS_PER_ROW), found[start : start + CARDS_PER_ROW]):
        with column:
            show_card(path)
