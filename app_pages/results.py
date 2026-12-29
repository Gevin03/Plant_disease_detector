"""Third page: how good the models are."""

import pandas as pd
import streamlit as st

import config
from web.data import get_class_scores, get_dataset_summary, get_scores, get_training_history

COLORS = {"EfficientNet-B0": "#1a8a54", "Baseline CNN": "#7b5be0"}
SCORE_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"}

scores = get_scores()
models = {config.MODEL_NAMES[name]: values for name, values in scores.items()}
best = scores[config.APP_MODEL]
test_images = get_dataset_summary()["splits"]["test"]

st.title("Model results")
st.write(f"Both models were tested on {test_images:,} photos of leaves they had never seen.")

for number, (column, (key, label)) in enumerate(zip(st.columns(4), SCORE_NAMES.items())):
    with column.container(border=True, key=f"card_score_{number}"):
        st.metric(f"{label}, {config.MODEL_NAMES[config.APP_MODEL]}", f"{best[key]:.1%}")

st.caption(
    f"{config.MODEL_NAMES[config.APP_MODEL]} needs about {best['cpu_latency_ms'] / 1000:.1f} seconds "
    "to check one photo on a normal laptop processor, including the heatmap."
)

score_column, training_column = st.columns(2, gap="large")
with score_column.container(key="section_scores"):
    st.subheader("Which model is better?")
    table = pd.DataFrame(
        {name: [round(values[key] * 100, 1) for key in SCORE_NAMES] for name, values in models.items()}
    )
    table.insert(0, "Score", list(SCORE_NAMES.values()))
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "dataset": {"source": table},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
            "series": [
                {
                    "type": "bar",
                    "name": name,
                    "encode": {"x": "Score", "y": name},
                    "itemStyle": {"color": COLORS[name], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top", "formatter": f"{{@[{number}]}}"},
                    "barMaxWidth": 36,
                }
                for number, name in enumerate(models, start=1)
            ],
        },
        height=360,
        alt="Scores of both models on the test photos",
    )

with training_column.container(key="section_training"):
    st.subheader("How fast did they learn?")
    history = get_training_history()
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": history},
            "xAxis": {"type": "category", "name": "Epoch", "nameLocation": "middle", "nameGap": 28},
            "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "{value}%"}},
            "series": [
                {
                    "type": "line",
                    "name": name,
                    "encode": {"x": "Epoch", "y": name},
                    "itemStyle": {"color": COLORS[name]},
                    "lineStyle": {"width": 2},
                    "symbolSize": 8,
                }
                for name in history.columns[1:]
            ],
        },
        height=360,
        alt="Validation accuracy of both models after each training epoch",
    )

with st.container(key="section_matrix"):
    st.subheader("Which diseases get mixed up?")
    st.write("Each row is the real condition and each column is the answer. A perfect model fills only the diagonal.")
    shown = st.segmented_control(
        "Model", list(scores), default=config.APP_MODEL, required=True, format_func=config.MODEL_NAMES.get, key="matrix"
    )
    matrix_column, table_column = st.columns(2, gap="large")
    matrix_column.image(
        config.OUTPUTS_DIR / f"confusion_matrix_{shown}.png",
        width="stretch",
        alt=f"Confusion matrix of {config.MODEL_NAMES[shown]} for the 15 leaf conditions",
    )
    percent = st.column_config.NumberColumn(format="%.1f%%")
    table_column.dataframe(
        get_class_scores(shown),
        hide_index=True,
        height="content",
        column_config={"Precision": percent, "Recall": percent, "F1-score": percent},
        alt=f"Scores of {config.MODEL_NAMES[shown]} for each of the 15 leaf conditions",
    )

with st.container(key="section_gradcam"):
    st.subheader("Where does it look?")
    st.write("Red areas mattered most for the answer (Grad-CAM). One test photo per condition.")
    st.image(
        config.OUTPUTS_DIR / "gradcam_gallery.png",
        width="stretch",
        alt="Fifteen leaves next to their heatmaps, which are mostly red on the leaf itself",
    )
