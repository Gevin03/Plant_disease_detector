"""Step 6: the website. This file only sets up the pages, which are in app_pages/.

python -m streamlit run app.py
"""

from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
PAGES_DIR = PROJECT_DIR / "app_pages"
WEB_DIR = PROJECT_DIR / "web"


@st.cache_resource(show_spinner="Getting the model ready. This takes a moment the first time.")
def warm_up() -> None:
    """Load PyTorch and the model once, while the visitor sees a message instead of a blank page."""
    from web.data import get_hero_scans

    get_hero_scans()


st.set_page_config(page_icon=":material/eco:", layout="wide")
st.logo(WEB_DIR / "logo.svg", size="large")
st.html(WEB_DIR / "style.css")

page = st.navigation(
    [
        st.Page(
            PAGES_DIR / "scanner.py",
            title="Leaf scanner",
            icon=":material/document_scanner:",
            default=True,
            help="Check a leaf photo and see the disease, the heatmap and what to do.",
        ),
        st.Page(
            PAGES_DIR / "disease_guide.py",
            title="Disease guide",
            icon=":material/menu_book:",
            help="Search all 15 leaf conditions, with a photo and advice for each.",
        ),
        st.Page(
            PAGES_DIR / "results.py",
            title="Model results",
            icon=":material/analytics:",
            help="Compare the two models on leaves they had never seen.",
        ),
        st.Page(
            PAGES_DIR / "fifteen_tests.py",
            title="15 tests",
            icon=":material/checklist:",
            help="Watch the model recognise one unseen leaf of every condition.",
        ),
        st.Page(
            PAGES_DIR / "training_data.py",
            title="Training data",
            icon=":material/dataset:",
            help="See the photos the models learned from and how they were prepared.",
        ),
    ],
    position="top",
)
warm_up()
page.run()
