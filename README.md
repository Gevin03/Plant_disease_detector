# Leaf disease detector

A website that looks at a photo of a leaf, names the disease, shows where it looked, and suggests what to do.
It knows 15 conditions of bell pepper, potato and tomato leaves, learned from the PlantVillage dataset.

**Try it live: [open the website](https://plantdiseasedetector-brrvrfxfyznpafvpodbwcw.streamlit.app)**

## Run the website on your computer

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Both trained models are included, so you do not need the dataset or a GPU to run it.

You can also check one photo from the terminal:

```bash
python predict.py samples/Tomato_Late_blight.jpg
```

## Pages

| Page | What it is for |
|---|---|
| Leaf scanner | Check a photo (upload, camera or sample), see the heatmap and advice, save the result as PDF, or check many photos at once |
| Disease guide | Search all 15 conditions |
| Model results | Scores, confusion matrix, score of every condition and Grad-CAM pictures |
| 15 tests | Runs the model live on one unseen leaf of every condition |
| Training data | The photos used, and how they are changed for training |
| About | The problem, the users, the steps and the timeline |

## How the code is organised

Read the files in this order:

| File | What it does |
|---|---|
| `config.py` | All settings: folders, image size, training options |
| `dataset.py` | Finds the images, splits them, resizes, normalizes and augments them |
| `model.py` | The baseline CNN and EfficientNet-B0 |
| `train.py` | Trains the models and saves them in `models/` |
| `evaluate.py` | Tests the models and saves scores and charts in `outputs/` |
| `predict.py` | Predicts one image and creates the Grad-CAM heatmap |
| `treatments.py` | Description and advice for each disease |
| `diagnosis_pdf.py` | Turns one result into a PDF |
| `app.py` | Starts the website and lists its pages |
| `app_pages/` | One file per page |
| `web/` | The look: animated parts (HTML, CSS, JavaScript), styles, logo and data loading |

Other folders: `samples/` has one test photo per condition, and `tests/` has the automated tests.

## Run the tests

```bash
python -m unittest -v tests.test_15_conditions   # the 15 test cases, one per condition
python -m unittest discover tests                # everything
```

## Train the models yourself

1. Download the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease).
2. Put the `PlantVillage` folder next to this project folder, or change `DATASET_DIR` in `config.py`.
3. Run the steps:

```bash
python dataset.py     # check the data, save preview charts and sample photos
python train.py       # train both models (a GPU is strongly recommended)
python evaluate.py    # test both models
```

On Windows, `pip install torch` installs the CPU version. To train on an NVIDIA GPU, get the right command from
[pytorch.org](https://pytorch.org/get-started/locally/).

## Put it online

**Streamlit Community Cloud (free):** push this folder to GitHub, sign in at
[share.streamlit.io](https://share.streamlit.io), choose the repository and select `app.py`.

**Docker (any cloud provider):**

```bash
docker build -t leaf-disease-detector .
docker run -p 8501:8501 leaf-disease-detector
```

The results and their limits are in [PROJECT_REPORT.md](PROJECT_REPORT.md).
