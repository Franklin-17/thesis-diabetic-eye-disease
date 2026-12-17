# Copyright (c) 2026 Franklin

"""
Evaluate the hierarchical diabetic eye disease classification pipeline
using the IDRiD dataset or a user-provided custom dataset.

The script loads the trained Phase 1 and Phase 2 models, performs image
preprocessing and inference, and generates evaluation reports and
per-image prediction results.
"""

import argparse
import numpy as np
import pandas as pd
import re
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import Dataset, DataLoader
from src.utils.preprocessing import crop_fundus_and_pad, CLAHETransform

# ======================================================
# CONFIG PATHS
# ======================================================
BASE_DIR = Path(__file__).resolve().parents[2]

# IDRiD dataset
IDRID_IMG_DIR  = BASE_DIR / "data" / "Idrid"
IDRID_CSV      = BASE_DIR / "data" / "Idrid_Annotation.csv"

# Model checkpoints
PHASE1_CKPT = BASE_DIR / "checkpoints" / "best_final_phase1.pth"
PHASE2_CKPT = BASE_DIR / "checkpoints" / "best_final_phase2.pth"

# Evaluation output
OUTPUT_DIR = BASE_DIR / "evaluation_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================================
# DATASET
# ======================================================
class FundusDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.img_dir / row["id_code"]

        image = Image.open(img_path).convert("RGB")

        # Your preprocessing
        image = crop_fundus_and_pad(image)
        image = CLAHETransform()(image)

        image = self.transform(image)
        label = int(row["diagnosis"])

        return image, label, row["id_code"]

def get_transforms():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225])
    ])


# ======================================================
# MODEL LOADING
# ======================================================
def create_model(num_classes=2):
    model = models.convnext_tiny(weights=None)

    # Same structure as training
    model.classifier[2] = nn.Linear(
        model.classifier[2].in_features,
        num_classes
    )
    return model

def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    model = create_model(num_classes=2)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)    # memastikan model berada pada perangkat yang sama dengan input gambar
    model.eval()

    return model


# ======================================================
# INFERENCE LOGIC
# ======================================================
@torch.no_grad()
def infer_batch_detailed(model1, model2, images, confidence_threshold=None):
    images = images.to(DEVICE)

    # ---- Phase 1 inference ----
    out1 = model1(images)

    # Convert logits into probabilities
    probs1 = torch.softmax(out1, dim=1)

    # Original predictions before confidence adjustment
    p1_raw = torch.argmax(probs1, dim=1)

    # Probability of DR (class 1)
    dr_conf = probs1[:, 1]

    final_preds = []
    phase1_raw_preds = []
    phase1_confidences = []
    phase1_preds = []
    phase2_preds = []

    for i, pred in enumerate(p1_raw):
        raw_pred = pred.item()
        confidence = dr_conf[i].item()

        phase1_raw_preds.append(raw_pred)
        phase1_confidences.append(confidence)

        # ---- Apply confidence gate only to DR predictions ----
        # Low-confidence DR predictions are reassigned to No DR (Class 0) for evaluation; 
        # this script does not use an Uncertain category.
        if (
            confidence_threshold is not None
            and raw_pred == 1
            and confidence < confidence_threshold
        ):
            gated_pred = 0
        else:
            gated_pred = raw_pred

        phase1_preds.append(gated_pred)

        # ---- If Phase 1 says No DR ----
        if gated_pred == 0:
            final_preds.append(0)
            phase2_preds.append("-")

        # ---- Continue to Phase 2 ----
        else:
            img = images[i].unsqueeze(0)
            out2 = model2(img)
            p2 = torch.argmax(out2, dim=1).item()

            phase2_preds.append(int(p2))

            if p2 == 0:
                final_preds.append(1)  # DR
            else:
                final_preds.append(2)  # DME

    return (
        final_preds,
        phase1_raw_preds,
        phase1_confidences,
        phase1_preds,
        phase2_preds
    )


# ======================================================
# METRICS
# ======================================================
def compute_specificity(cm):
    """
    Specificity per class from 3x3 confusion matrix
    """
    specs = []
    for i in range(3):
        tn = cm.sum() - (cm[i,:].sum() + cm[:,i].sum() - cm[i,i])
        fp = cm[:,i].sum() - cm[i,i]

        spec = tn / (tn + fp + 1e-7)
        specs.append(spec)

    return specs


def save_report(name, y_true, y_pred, output_dir):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    cm_df = pd.DataFrame(
        cm,
        index=["NoDR", "DR", "DME"],
        columns=["NoDR", "DR", "DME"]
    )

    cm_path = output_dir / "confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    print("Saved:", cm_path)

    report = classification_report(y_true, y_pred, zero_division=0, digits=6, labels=[0,1,2], target_names=["NoDR","DR","DME"])
    specs = compute_specificity(cm)
    txt_path = output_dir / "report.txt"

    with open(txt_path, "w") as f:
        f.write(f"DATASET: {name.upper()}\n\n")

        f.write("Distribution:\n")
        unique, counts = np.unique(y_true, return_counts=True)
        for u,c in zip(unique, counts):
            f.write(f"Class {u}: {c}\n")

        f.write("\nConfusion Matrix (3x3):\n")
        f.write(str(cm) + "\n\n")

        f.write("Specificity per class:\n")
        f.write(f"NoDR: {specs[0]:.4f}\n")
        f.write(f"DR  : {specs[1]:.4f}\n")
        f.write(f"DME : {specs[2]:.4f}\n\n")

        f.write("Classification Report:\n")
        f.write(report)

    print("Saved:", txt_path)


# ======================================================
# MAIN TEST FUNCTION
# ======================================================
def run_test(
    dataset_name,
    confidence_threshold=None,
    custom_img_dir=None,
    custom_csv=None,
    run_name=None
):
    if dataset_name == "idrid":
        img_dir = IDRID_IMG_DIR
        csv_path = IDRID_CSV

    elif dataset_name == "custom":
        if custom_img_dir is None or custom_csv is None:
            raise ValueError(
                "Custom dataset requires both image directory "
                "and annotation CSV."
            )
        img_dir = Path(custom_img_dir)
        csv_path = Path(custom_csv)

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # Validate custom run name
    if dataset_name == "custom":
        if not run_name:
            raise ValueError(
                "Custom dataset requires a run name. "
                "Use the --run-name argument."
            )

        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
            raise ValueError(
                "Run name may only contain letters, numbers, "
                "hyphens, and underscores."
            )

    # Determine output directory
    threshold_tag = (
        "default"
        if confidence_threshold is None
        else f"gate{int(confidence_threshold * 100)}"
    )

    result_name = (
        f"idrid_{threshold_tag}"
        if dataset_name == "idrid"
        else f"{run_name}_{threshold_tag}"
    )

    # Validate paths
    if not Path(img_dir).is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {img_dir}"
        )

    if not Path(csv_path).is_file():
        raise FileNotFoundError(
            f"Annotation CSV not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    # Validate annotation columns
    required_columns = {"id_code", "diagnosis"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Annotation CSV must contain columns: "
            "'id_code' and 'diagnosis'."
        )

    # Validate class labels
    if not set(df["diagnosis"].unique()).issubset({0, 1, 2}):
        raise ValueError(
            "Diagnosis labels must be 0, 1, or 2."
        )

    # Create evaluation output directory
    run_output_dir = OUTPUT_DIR / result_name
    run_output_dir.mkdir(parents=True, exist_ok=True)

    dataset = FundusDataset(
        df,
        img_dir,
        get_transforms()
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    # Load models
    model1 = load_model(PHASE1_CKPT)
    model2 = load_model(PHASE2_CKPT)

    all_true = []
    all_pred = []
    all_names = []
    all_p1_raw = []
    all_p1_confidence = []
    all_p1 = []
    all_p2 = []

    for imgs, labels, names in loader:
        (
            preds,
            p1_raw,
            p1_confidence,
            p1,
            p2
        ) = infer_batch_detailed(
            model1,
            model2,
            imgs,
            confidence_threshold
        )

        all_true.extend(labels.numpy().tolist())
        all_pred.extend(preds)
        all_names.extend(names)
        all_p1_raw.extend(p1_raw)
        all_p1_confidence.extend(p1_confidence)
        all_p1.extend(p1)
        all_p2.extend(p2)

    # Save detailed predictions
    result_df = pd.DataFrame({
        "filename": all_names,
        "true_label": all_true,
        "phase1_raw_pred": all_p1_raw,
        "phase1_dr_confidence": all_p1_confidence,
        "phase1_pred": all_p1,
        "phase2_pred": all_p2,
        "final_pred": all_pred
    })

    csv_out = run_output_dir / "predictions.csv"
    result_df.to_csv(csv_out, index=False)

    print("Saved:", csv_out)

    # Save evaluation report
    save_report(result_name, all_true, all_pred, run_output_dir)


# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["idrid", "custom"],
        required=True
    )

    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Image directory for custom dataset."
    )

    parser.add_argument(
        "--annotation-csv",
        type=str,
        default=None,
        help="Annotation CSV for custom dataset."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Custom name to identify the evaluation run."
    )

    args = parser.parse_args()

    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")

    if args.dataset == "custom":
        if not args.image_dir or not args.annotation_csv:
            parser.error(
                "Custom dataset requires --image-dir "
                "and --annotation-csv."
            )

    run_test(
        dataset_name=args.dataset,
        confidence_threshold=args.threshold,
        custom_img_dir=args.image_dir,
        custom_csv=args.annotation_csv,
        run_name=args.run_name
    )
