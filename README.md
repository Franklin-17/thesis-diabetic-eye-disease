# Diabetic Eye Disease Classification Using ConvNeXt

A hierarchical deep learning approach for classifying diabetic eye disease from retinal fundus images using the ConvNeXt architecture.

## Project Overview

This project implements a hierarchical image classification pipeline to classify diabetic eye disease based on retinal fundus images.

The pipeline consists of two classification phases:

- **Phase 1:** Classifies an image into No Diabetic Retinopathy (No DR) or Diabetic Retinopathy (DR), including cases with or without Diabetic Macular Edema (DME).
- **Phase 2:** Further classifies DR-positive images into DR without Diabetic Macular Edema (DR) or DR with Diabetic Macular Edema (DME).

The project also includes a Streamlit web application for running the trained classification pipeline.

## Inference Architecture

The overall inference architecture of the proposed hierarchical classification pipeline is illustrated below.

![System Architecture](docs/inference_architecture.png)

## Classification Categories

The classification pipeline identifies three diabetic eye disease categories:

1. **No DR:** No signs of diabetic retinopathy.
2. **DR:** Diabetic retinopathy without diabetic macular edema.
3. **DME:** Diabetic retinopathy with diabetic macular edema.

The system uses a hierarchical two-phase classification approach. Although the terms DR and DME are used to describe the final diagnostic categories, the meaning of DR differs depending on the classification phase.

### Phase 1 — DR Classification

Phase 1 distinguishes between:

- **No DR (Class 0):** Images without diabetic retinopathy.
- **DR (Class 1):** Images with diabetic retinopathy, regardless of whether DME is present.

In this phase, DR represents all images with diabetic retinopathy, including both cases with and without DME.

### Phase 2 — DME Classification

Phase 2 processes DR-positive images from Phase 1 and distinguishes between:

- **DR (Class 0):** Images with diabetic retinopathy but without diabetic macular edema.
- **DME (Class 1):** Images with both diabetic retinopathy and diabetic macular edema.

In this phase, DR specifically represents diabetic retinopathy without DME, while DME represents diabetic retinopathy with DME.

The numerical class labels are assigned independently in each phase. Therefore, the same numerical label does not necessarily represent the same disease category across both phases.

### Classification Outcomes

The web application displays the following outcomes:

- **No DR:** No signs of diabetic retinopathy.
- **DR:** Diabetic retinopathy without diabetic macular edema.
- **DME:** Diabetic retinopathy with diabetic macular edema.
- **Uncertain:** The application cannot provide a definitive classification based on the confidence threshold rule.

**Uncertain is not a trained disease class.** It is an additional classification status produced by the web application during Phase 1 when the model's confidence in a DR prediction does not meet the required threshold.

## Methodology

The classification pipeline uses **ConvNeXt Tiny** as its backbone architecture and follows a hierarchical two-phase classification approach.

The image preprocessing pipeline consists of the following steps:

1. **Fundus Region Cropping:** Extracts the retinal fundus region from the original image.
2. **Square Padding:** Adds padding to produce a square image while preserving the original aspect ratio.
3. **Contrast Limited Adaptive Histogram Equalization (CLAHE):** Enhances local image contrast.
4. **Resizing:** Resizes the processed image to 224 × 224 pixels.
5. **ImageNet Normalization:** Normalizes image pixel values using the mean and standard deviation of the ImageNet dataset.

Both classification phases use ConvNeXt Tiny pretrained on ImageNet. Phase 1 performs the initial classification between No DR and DR, while Phase 2 further classifies DR-positive images into DR without DME and DR with DME.

The training scripts use separate training and validation datasets for each phase. The Phase 1 checkpoint is selected based on validation DR recall, while the Phase 2 checkpoint is selected based on validation Macro-F1, with validation accuracy used as a tie-breaker.

## Confidence Threshold

The classification pipeline applies a confidence threshold to Phase 1 predictions to control how DR-positive predictions are handled during inference.

The primary confidence threshold is set to **0.8**, based on exploratory experiments using the IDRiD dataset. Several threshold values (0.5, 0.6, 0.7, 0.8, and 0.85) were examined. Increasing the threshold from 0.5 to 0.8 improved nearly all evaluated metrics, although minor declines occurred in some metrics. Increasing it further to 0.85 resulted in a less favorable trade-off.

The threshold value of **0.8** was selected as the default operating threshold for the web application based on exploratory experiments using the IDRiD dataset. Although this value also served as an important reference point during the research evaluation, the standalone evaluation script allows users to specify the threshold through the `--threshold` argument. Therefore, the threshold used during evaluation is configurable and is not fixed at 0.8.

The threshold is applied only when Phase 1 predicts DR. Predictions classified as No DR are not subject to this confidence check.

### Web Application

In the web application, if Phase 1 predicts DR but its confidence score is below the threshold, the result is displayed as **Uncertain**. If the confidence score meets or exceeds the threshold, the image is passed to Phase 2 for further classification.

### Standalone Evaluation

In the standalone evaluation script, if Phase 1 predicts DR but its confidence score is below the specified threshold, the prediction is remapped to **No DR (Class 0)**. Otherwise, the original Phase 1 prediction is retained and DR-positive images are passed to Phase 2.

Unlike the web application, the standalone evaluation script does not produce an Uncertain category. Its final predictions remain within the three diagnostic categories: No DR, DR without DME, and DR with DME.

## Repository Structure

```text
thesis-diabetic-eye-disease/
│
├── checkpoints/                # Downloaded model checkpoints for evaluation (not tracked)
│   ├── best_final_phase1.pth
│   └── best_final_phase2.pth
│
├── data/                       # Dataset images and annotation CSV files (not included)
│   ├── *dataset/
│   ├── *train_annotation.csv
│   ├── *validation_annotation.csv
│   └── *test_annotation.csv
│
├── docs/
│   └── inference_architecture.png
│
├── evaluation_outputs/         # Generated evaluation results (not included)
│   └── *standalone_evaluation_run/
│       ├── confusion_matrix.csv
│       ├── predictions.csv
│       └── report.txt
│
├── src/
│   ├── datasets/
│   │   └── fundus_dataset.py
│   ├── evaluation/
│   │   └── test_pipeline.py
│   ├── training/
│   │   ├── train_final_phase1.py
│   │   └── train_final_phase2.py
│   └── utils/
│       ├── dataloader.py
│       └── preprocessing.py
│
├── training_outputs/           # Generated training results (not included)
│   ├── phase1/
│   │   ├── epoch_metrics.csv
│   │   ├── training_curves.png
│   │   └── training_log.txt
│   └── phase2/
│       ├── epoch_metrics.csv
│       ├── training_curves.png
│       └── training_log.txt
│
├── webapp/
│   ├── assets/
│   ├── checkpoints/            # Downloaded model checkpoints (not tracked)
│   │   ├── best_final_phase1.pth
│   │   └── best_final_phase2.pth
│   ├── pages/
│   │   ├── 1_How_to_Use.py
│   │   └── 2_Information.py
│   ├── utils/
│   │   └── preprocessing.py
│   ├── Home.py
│   └── home_page.py
│
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

**Key directories and files:**

- `checkpoints/`: Stores model checkpoints used by the training and standalone evaluation scripts.
- `data/`: Contains the datasets and annotation CSV files required for training and evaluation.
- `docs/`: Contains project documentation and the inference architecture diagram.
- `src/`: Contains the core implementation, including dataset handling, model training, evaluation, and utility functions.
- `training_outputs/`: Stores generated training logs, metrics, and training curves.
- `evaluation_outputs/`: Stores generated evaluation reports, predictions, and confusion matrices.
- `webapp/`: Contains the Streamlit application, its pages, assets, preprocessing utilities, and model checkpoints.

## Requirements

The project requires **Python 3.12** and the following dependencies:

- PyTorch 2.7.0 (CPU version)
- Torchvision 0.22.0 (CPU version)
- NumPy 1.26.4
- Pandas 2.2.3
- Pillow 11.1.0
- Scikit-learn 1.6.1
- Matplotlib 3.10.1
- tqdm 4.67.1
- OpenCV 4.11.0.86
- Streamlit 1.51.0

PyTorch and Torchvision are installed separately using the CPU-only distribution. The remaining dependencies are listed in `requirements.txt`.

## Installation

Follow the steps below to set up the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Franklin-17/thesis-diabetic-eye-disease.git
cd thesis-diabetic-eye-disease
```

### 2. Create and Activate a Virtual Environment

Make sure Python 3.12 is installed.

```powershell
py -3.12 -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch and Torchvision

Install the CPU-only versions of PyTorch and Torchvision:

```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install the Remaining Dependencies

Install the other project dependencies using `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 5. Download Model Checkpoints

Download the required model checkpoints from the [Model Checkpoints](#model-checkpoints) section and place them in the appropriate directories as described there.

## Model Checkpoints

The pretrained model checkpoints required to run the project are available on Google Drive:

**[Download Model Checkpoints](https://drive.google.com/drive/folders/1F7QQHUCEFqatFxWJbccdVRDIf4799hre)**

The following checkpoint files are required:

| Filename | Description |
|---|---|
| `best_final_phase1.pth` | Phase 1 model checkpoint (No DR vs DR) |
| `best_final_phase2.pth` | Phase 2 model checkpoint (DR without DME vs DR with DME) |

After downloading, place the checkpoint files in the following directories:

**For training and standalone evaluation:**

```text
checkpoints/
├── best_final_phase1.pth
└── best_final_phase2.pth
```

**For the Streamlit web application:**

```text
webapp/
└── checkpoints/
    ├── best_final_phase1.pth
    └── best_final_phase2.pth
```

Both directories require copies of the two checkpoint files. The checkpoints are not included in the Git repository due to their file sizes.

## Dataset Preparation

Dataset files are not included in this repository. Users must obtain the datasets separately and ensure that their use complies with the respective dataset terms and licenses.

The research uses the following datasets:

- **APTOS:** Used for Phase 1 training and validation.
- **MESSIDOR:** Used for Phase 2 training and validation.
- **IDRiD:** Used for external evaluation and selected fundus image examples in the web application.

Place the datasets and their annotation files under the local `data/` directory. Make sure their directory structure and file locations match the paths configured in the corresponding scripts.

The `data/` directory is excluded from Git tracking.

### Dataset-specific Label Mapping

The original datasets use different annotation schemes. Therefore, their annotations were mapped into three project-level diagnostic categories: No DR, DR, and DME, according to the criteria used in this research.

**APTOS — Phase 1 Training and Validation**

- Original label `0`: Mapped to **No DR**.
- Original labels `1–4`: Grouped into **DR**, representing diabetic retinopathy at different severity levels.

**MESSIDOR — Phase 2 Training and Validation**

The annotations were prepared based on the following criteria:

- "Retinopathy grade" `1–3` and "Risk of macular edema" `0`: Mapped to **DR** (DR without DME).
- "Risk of macular edema" `1–2`: Mapped to **DME** (DR with DME).

The final MESSIDOR dataset and annotations used in this research were prepared according to the information provided on the [official MESSIDOR website](https://www.adcis.net/en/third-party/Messidor/).

**IDRiD — External Evaluation**

- "Retinopathy grade" `0`: Mapped to **No DR**.
- "Retinopathy grade" `1–4` and "Risk of macular edema" `0`: Mapped to **DR** (DR without DME).
- "Risk of macular edema" `1–2`: Mapped to **DME** (DR with DME).

These mappings represent the annotation criteria applied in this research and should not be interpreted as the original label definitions shared across all datasets.

### CSV Annotation Format

The training and evaluation scripts use CSV annotation files to associate fundus images with their corresponding diagnostic labels.

Each CSV file must contain the following columns:

| Column | Description | Example |
|---|---|---|
| `id_code` | Image filename, including its file extension. | `image_001.jpg` |
| `diagnosis` | Numerical diagnostic label. | `0` |

Example of the project-level annotation format:

```csv
id_code,diagnosis
image_001.jpg,0
image_002.jpg,1
image_003.jpg,2
image_004.jpg,0
```

After applying the dataset-specific label mapping described above, the annotations are represented using the following project-level three-class format:

| Label | Diagnostic Category |
|---:|---|
| 0 | No DR |
| 1 | DR (DR without DME) |
| 2 | DME (DR with DME) |

The `id_code` values must match the actual image filenames in the corresponding image directory.

### Phase-specific Label Preparation

The training and validation CSV files must use label mappings appropriate for each training phase.

**Phase 1:** Uses two classes:

- `0`: No DR.
- `1`: DR, with or without DME.

Images with project-level label `2` (DME) must be represented as label `1` in the Phase 1 training and validation CSV files.

Example:

```csv
id_code,diagnosis
image_001.jpg,0
image_002.jpg,1
image_003.jpg,1
image_004.jpg,0
```

**Phase 2:** Uses only DR-positive images. The `diagnosis` labels must be prepared as follows:

- `0`: DR (DR without DME).
- `1`: DME (DR with DME).

The project-level labels `1` and `2` must therefore be manually remapped to `0` and `1`, respectively, in the training and validation CSV files before training.

Example:

```csv
id_code,diagnosis
image_002.jpg,0
image_003.jpg,1
image_005.jpg,0
image_006.jpg,1
```

This remapping is performed during dataset preparation, not automatically by the training script.

### Training and Validation Splits

The training scripts require separate CSV annotation files for training and validation for each phase.

- **Training CSV:** Contains image filenames and prepared labels used for model training.
- **Validation CSV:** Contains image filenames and prepared labels used for model validation and model selection.

The dataset must be split into training and validation subsets before running the training scripts. The scripts do not automatically split a single annotation CSV into these subsets.

### Evaluation Annotations

The evaluation script uses the project-level three-class format:

| Label | Diagnostic Category |
|---:|---|
| 0 | No DR |
| 1 | DR (DR without DME) |
| 2 | DME (DR with DME) |

Unlike the Phase 2 training annotations, evaluation labels are not remapped into a binary format. The evaluation pipeline uses all three diagnostic categories to assess the final classification results.

## Training

Run the training scripts from the repository root.

### Phase 1

```bash
python -m src.training.train_final_phase1
```

### Phase 2

```bash
python -m src.training.train_final_phase2
```

Training outputs are saved in the `training_outputs/` directory. Each training run generates the following files:

| File | Description |
|---|---|
| `training_log.txt` | Records training progress and relevant information. |
| `epoch_metrics.csv` | Stores training and validation metrics for each epoch. |
| `training_curves.png` | Visualizes the training and validation metrics over epochs. |

The best model checkpoints are saved separately in the `checkpoints/` directory.

## Evaluation

The evaluation script supports the IDRiD dataset and custom datasets. It evaluates the complete hierarchical classification pipeline and generates per-image predictions, a confusion matrix, and a classification report.

Run the evaluation commands from the repository root.

### Evaluate using IDRiD

```bash
python -m src.evaluation.test_pipeline --dataset idrid
```

The script uses the default IDRiD image directory and annotation CSV under the repository's `data/` directory.

### Evaluate using a custom dataset

```bash
python -m src.evaluation.test_pipeline --dataset custom --image-dir "PATH_TO_IMAGE_DIRECTORY" --annotation-csv "PATH_TO_ANNOTATION_CSV" --run-name "CUSTOM_RUN_NAME"
```

Replace the placeholder paths and run name with your own values. The custom dataset must contain an annotation CSV with the required `id_code` and `diagnosis` columns.

### Confidence Threshold

The `--threshold` argument optionally applies a confidence gate to Phase 1 predictions. Its value must be between `0` and `1`.

For example, to evaluate using a threshold of `0.8`:

```bash
python -m src.evaluation.test_pipeline --dataset idrid --threshold 0.8
```

The confidence gate is applied only when Phase 1 predicts DR. If the DR confidence is below the specified threshold, the prediction is reassigned to No DR (class 0). The evaluation script does not use an `Uncertain` category.

If `--threshold` is omitted, no confidence gate is applied.

### Evaluation Outputs

All evaluation results are saved in the `evaluation_outputs/` directory, inside a separate subdirectory for each evaluation run.

The output directory is named according to the dataset or custom run name and the selected threshold. For example:

- `evaluation_outputs/idrid_default/` — IDRiD evaluation without a confidence threshold.
- `evaluation_outputs/idrid_gate80/` — IDRiD evaluation with a threshold of 0.8.
- `evaluation_outputs/custom_run_gate80/` — Custom dataset evaluation with a run name of `custom_run` and a threshold of 0.8.

Each evaluation run generates the following files:

| File | Description |
|---|---|
| `predictions.csv` | Stores the ground-truth labels and detailed predictions for each image, including Phase 1 predictions, DR confidence, Phase 2 predictions, and final predictions. |
| `confusion_matrix.csv` | Stores the 3 × 3 confusion matrix for No DR, DR, and DME. |
| `report.txt` | Contains the class distribution, confusion matrix, per-class specificity, and classification report. |

The `predictions.csv` file includes these columns:

- `filename`: Image filename.
- `true_label`: Ground-truth class label.
- `phase1_raw_pred`: Original Phase 1 prediction before confidence adjustment.
- `phase1_dr_confidence`: Predicted probability of DR from Phase 1.
- `phase1_pred`: Phase 1 prediction after confidence adjustment.
- `phase2_pred`: Phase 2 prediction, or `-` when Phase 2 is not executed.
- `final_pred`: Final three-class prediction.

## Web Application

The project includes a Streamlit application for running the hierarchical classification pipeline.

Before running the application, make sure that both trained model checkpoints have been downloaded and placed in `webapp/checkpoints/`. Refer to the [Model Checkpoints](#model-checkpoints) section for the download link.

Start the application from the repository root:

```bash
streamlit run webapp/Home.py
```

The application provides:

- An overview of the classification system.
- Instructions for using the application.
- Information about the methodology.
- Classification results: No DR, DR, DME, or Uncertain.

## Disclaimer

This project was developed for academic and research purposes. Its classification results are not intended to replace professional medical examination, diagnosis, or clinical judgment.

## Acknowledgements and Dataset References

This research uses the following retinal fundus image datasets:

### 1. APTOS 2019 Blindness Detection

The APTOS 2019 Blindness Detection dataset was used for Phase 1 model training and validation.

- **Dataset source:** [APTOS 2019 Blindness Detection — Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
- **Suggested citation:**

  Karthik, Maggie, and Sohier Dane. *APTOS 2019 Blindness Detection*. Kaggle, 2019. [https://www.kaggle.com/competitions/aptos2019-blindness-detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection).

The dataset is subject to the Kaggle competition rules.

### 2. MESSIDOR

The MESSIDOR dataset was used for Phase 2 model training and validation.

- **Dataset source:** [MESSIDOR — ADCIS](https://www.adcis.net/en/third-party/Messidor/)
- **Recommended publication:**

  Decencière, E., et al. "Feedback on a publicly distributed database: the Messidor database." *Image Analysis & Stereology*, vol. 33, no. 3, pp. 231–234, 2014. [https://doi.org/10.5566/ias.1155](https://doi.org/10.5566/ias.1155).

The MESSIDOR program requests users to include the following acknowledgement:

> Kindly provided by the Messidor program partners (see https://www.adcis.net/en/third-party/messidor/).

The dataset is provided free of charge for research and educational purposes. Redistribution and unauthorized commercial use are prohibited.

### 3. Indian Diabetic Retinopathy Image Dataset (IDRiD)

The IDRiD dataset was used for external evaluation and selected fundus image examples in the web application.

- **Dataset source:** [IDRiD — Official Dataset Website](https://idrid.grand-challenge.org/Data/)
- **Dataset repository:** [Indian Diabetic Retinopathy Image Dataset — IEEE DataPort](https://doi.org/10.21227/H25W98)
- **Data descriptor:**

  Porwal, P., Pachade, S., Kamble, R., et al. "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research." *Data*, vol. 3, no. 3, p. 25, 2018. [https://doi.org/10.3390/data3030025](https://doi.org/10.3390/data3030025).

- **Challenge publication:**

  Porwal, P., et al. "IDRiD: Diabetic Retinopathy – Segmentation and Grading Challenge." *Medical Image Analysis*, vol. 59, p. 101561, 2020. [https://doi.org/10.1016/j.media.2019.101561](https://doi.org/10.1016/j.media.2019.101561).

The IDRiD dataset is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

### 4. Fundus Image Credit

The web application also includes the following fundus image:

- **Image:** [Fundus photograph of normal left eye](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg)
- **Author:** Mikael Häggström.
- **Source publication:**

  Häggström, M. (2014). "Medical gallery of Mikael Häggström 2014." *WikiJournal of Medicine*, vol. 1, no. 2. [https://doi.org/10.15347/wjm/2014.008](https://doi.org/10.15347/wjm/2014.008).

- **License:** [Creative Commons CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/).

### Dataset Usage Notice

The author acknowledges the researchers, institutions, and organizations responsible for collecting, annotating, and making these datasets available to the research community.

Dataset files are not included in this repository. Users must obtain the datasets from their respective sources and comply with the applicable terms and licensing conditions.