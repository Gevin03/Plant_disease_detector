# Project report: automated plant disease detection

## 1. Goal

Farmers often look for plant diseases by eye, which is slow and easy to get wrong. This project is a web app that
names the disease in a leaf photo within seconds, shows where the model looked, and suggests what to do.

## 2. Dataset

The project uses the PlantVillage dataset from Kaggle. This Kaggle version has **20,638 images in 15 classes** of bell
pepper, potato and tomato. The project brief mentions about 54,000 images in 38 classes, which is the full
PlantVillage collection.

![Number of images in each class](outputs/class_distribution.png)

Checking the data showed four things that needed care:

| Finding | What the code does |
|---|---|
| The download has a second copy of the dataset inside it | Skips the copy |
| One file is not an image | Uses only JPG and PNG files |
| Some tomato leaves were photographed several times | Keeps all photos of a leaf in the same split |
| The largest class is 21 times bigger than the smallest | Makes mistakes on small classes cost more in training |

The third point matters most. If photos of one leaf were in both the training and the test data, the test score would
look better than it should.

| Split | Images | Used for |
|---|---|---|
| Training | 14,438 | Teaching the model |
| Validation | 3,104 | Choosing the best version |
| Test | 3,096 | The final score |

## 3. Method

**Preparing images.** Every image is resized to 224x224. Pixels are scaled to 0-1 and then normalized with the
ImageNet averages that the pre-trained model expects. Training images are also randomly flipped, rotated, zoomed and
changed in brightness and contrast.

![Augmented versions of one leaf](outputs/augmentation.png)

**Models.**

- **Baseline CNN:** four convolution blocks trained from scratch. It is the score to beat.
- **EfficientNet-B0:** already trained on ImageNet, then fine-tuned on the leaves. It was chosen because it is small
  (16 MB), which keeps the web app light.

**Training.** Both use the AdamW optimizer and a class-weighted loss. The version with the best validation accuracy
is saved.

**Grad-CAM.** The heatmap shows which parts of the leaf raised the score of the predicted disease.

## 4. Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Baseline CNN (8 epochs) | 93.4% | 91.6% | 93.6% | 92.3% |
| **EfficientNet-B0 (5 epochs)** | **99.7%** | **99.5%** | **99.7%** | **99.6%** |

Precision, recall and F1 are averages in which every class counts equally. Both models pass the target in the brief,
which was more than 90% accuracy. The website uses EfficientNet-B0.

Checking one photo with EfficientNet-B0 takes about 0.2 seconds on a laptop CPU, including the heatmap.

![Validation accuracy during training](outputs/training_curves.png)

EfficientNet-B0 starts from ImageNet knowledge, so it was better after one epoch than the baseline was after eight.

![Confusion matrix](outputs/confusion_matrix_efficientnet.png)

EfficientNet-B0 got 10 of 3,096 test images wrong, all of them tomato leaves. Four were Tomato - Target Spot leaves,
and two of those were taken for Spider Mites. Another three were mix-ups between early blight and late blight.

The scores of every condition are in `outputs/class_scores_efficientnet.csv` and on the website.

**The 15 test cases.** The automated tests check one unseen leaf of each condition. All 15 are recognised correctly.

![Grad-CAM for one test image per class](outputs/gradcam_gallery.png)

In these examples the model looks mainly at the leaf and not the background.

## 5. Website

The Streamlit website has six pages:

- **Leaf scanner:** upload a photo, take one with a phone camera, or try a sample. It shows the disease, the
  confidence, a suggested action and the heatmap. It warns the user when confidence is below 70%. Several photos can
  be checked at once and saved as a CSV file, and each result can be saved as a PDF.
- **Disease guide:** search all 15 conditions, with a photo and advice for each.
- **Model results:** compare the two models and see the scores of every condition.
- **15 tests:** watch the model recognise one unseen leaf of every condition.
- **Training data:** see the photos per class and try the augmentation.
- **About:** the problem, the users, the steps and the timeline.

Animations switch off for visitors who have turned on "reduce motion" on their device.

## 6. Limits

- All photos show one leaf on a plain background. Accuracy on photos taken in a field will be lower and has not been
  measured.
- The model only knows these 15 classes. It will still give an answer for any other plant or disease.
- Only 23 test images show healthy potato leaves, so the score of that class is less certain.
- The advice is general. Farmers should follow product labels and local rules.

## 7. Suggested timeline

| Week | Milestone |
|---|---|
| 1 | Check and prepare the dataset |
| 2 | Train the baseline CNN |
| 3 | Fine-tune EfficientNet-B0 |
| 4 | Evaluate and add Grad-CAM |
| 5 | Build and test the web app |
| 6 | Put the app online and finish the report |
