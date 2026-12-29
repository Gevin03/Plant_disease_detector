"""Fourth page: check the model on one unseen leaf of each condition."""

import time

import streamlit as st
from PIL import Image

import config
from predict import draw_heatmap, predict
from treatments import display_name
from web.data import get_model, sample_paths, trained_models

CARDS_PER_ROW = 5


def run_tests(model_name: str) -> list[dict]:
    """Predict every sample leaf and note if the answer is right."""
    model, class_names = get_model(model_name)
    paths = sample_paths()
    bar = st.progress(0.0, text="Checking the leaves")
    results = []
    for number, path in enumerate(paths, start=1):
        photo = Image.open(path)
        start = time.perf_counter()
        result = predict(photo, model, class_names)
        results.append({
            "expected": display_name(path.stem),
            "answer": display_name(result.class_name),
            "confidence": result.confidence,
            "passed": result.class_name == path.stem,
            "milliseconds": (time.perf_counter() - start) * 1000,
            "picture": draw_heatmap(photo, result.heatmap),
        })
        bar.progress(number / len(paths), text=f"Checked {number} of {len(paths)}")
    bar.empty()
    return results


def show_test(number: int, test: dict) -> None:
    with st.container(border=True, height="stretch", key=f"card_test_{number}"):
        st.image(test["picture"], width="stretch", alt=f"Heatmap of a leaf with {test['expected']}")
        if test["passed"]:
            st.badge("Passed", icon=":material/check:", color="green")
        else:
            st.badge("Failed", icon=":material/close:", color="red")
        st.markdown(f"**{number}. {test['expected']}**")
        st.caption(f"Answer: {test['answer']}, {test['confidence']:.1%} sure")


st.title("The 15 tests")
st.write(
    "One leaf for each condition the model knows. These photos were not used in training, "
    "so the model has to recognise the disease by itself."
)

with st.container(horizontal=True, vertical_alignment="bottom"):
    model_name = st.selectbox(
        "Model", trained_models(), format_func=config.MODEL_NAMES.get, key="test_model", width=260
    )
    st.button("Run the tests again", icon=":material/play_arrow:", type="primary", key="run_tests")

tests = run_tests(model_name)
passed = sum(test["passed"] for test in tests)
average_time = sum(test["milliseconds"] for test in tests) / len(tests)
message = f"{passed} of {len(tests)} tests passed. Each leaf took about {average_time:.0f} milliseconds."
if passed == len(tests):
    st.success(message, icon=":material/task_alt:")
else:
    st.warning(message, icon=":material/error:")

for start in range(0, len(tests), CARDS_PER_ROW):
    row = tests[start : start + CARDS_PER_ROW]
    for number, (column, test) in enumerate(zip(st.columns(CARDS_PER_ROW), row), start=start + 1):
        with column:
            show_test(number, test)
