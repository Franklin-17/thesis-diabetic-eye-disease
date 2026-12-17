# Copyright (c) 2026 Franklin

"""
Training script for Phase 1 of the hierarchical diabetic eye disease classification model.
Trains a ConvNeXt Tiny model to classify fundus images into No DR or DR-positive (with/without DME;
not final output; DR-positive images proceed to Phase 2 for further classification) using the APTOS
dataset.

Diagnosis Output:
0 - No DR
1 - DR (with or without DME)
"""

import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix, recall_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models, transforms
from tqdm import tqdm

from src.utils.dataloader import get_dataloaders
from src.utils.preprocessing import crop_fundus_and_pad, CLAHETransform

# PART: CONFIGURATION
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "APTOS"
TRAIN_CSV = BASE_DIR / "data" / "Aptos_Train.csv"
VAL_CSV = BASE_DIR / "data" / "Aptos_Val.csv"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
DOCS_DIR = BASE_DIR / "training_outputs" / "phase1"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_EPOCHS = 50
PATIENCE = 10
LEARNING_RATE = 0.00005
NUM_CLASSES = 2
SEED = 42 

# PART: MAIN
def main():
    """
    Run Phase 1 model training, validation, checkpointing, and reporting.
    """
        
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # === Define seed & device adjustment ===
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # === Load CSV for class counts ===
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    train_counts = train_df['diagnosis'].value_counts().sort_index()
    val_counts = val_df['diagnosis'].value_counts().sort_index()

    print("Train data distribution:")
    print(train_counts, "\n")
    print("Val data distribution:")
    print(val_counts, "\n")

# PART: TRANSFORMS 
    train_transform = transforms.Compose([
        transforms.Lambda(crop_fundus_and_pad),                                 
        transforms.Lambda(CLAHETransform()),
        transforms.Resize(IMG_SIZE),                                            # Resize PIL image to 224 × 224
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),                                                  # Convert PIL image to tensor and scale pixel values to [0, 1]
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) # [0, 1] → ~[-2, +2] 
    ])

    val_transform = transforms.Compose([
        transforms.Lambda(crop_fundus_and_pad),
        transforms.Lambda(CLAHETransform()),
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

# PART: DATALOADER 
    train_loader, val_loader = get_dataloaders(
        TRAIN_CSV, VAL_CSV, DATA_DIR,
        train_transform, val_transform,
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )

# PART: MODEL CONFIG - TINY & FREEZE HALF
    model = models.convnext_tiny(weights="IMAGENET1K_V1")
    # Froze ConvNeXt layers: Stem, Stage 1, Downsampling before Stage 2
    for layer in list(model.features.children())[:3]:       
        for param in layer.parameters():
            param.requires_grad = False
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    model.to(device)

#PART: CRITERION & OPTIMIZER & LR SCHEDULER
    criterion = nn.CrossEntropyLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    patience_counter = 0
    best_val_dr_recall = -1
    best_val_acc = -1
    best_epoch = -1
    best_all_preds = None
    best_all_labels = None

    train_losses, val_losses, train_accs, val_accs, train_dr_recalls, val_dr_recalls = [], [], [], [], [], []
    epoch_metrics, log_lines = [], []

    total_start = time.time()
    current_epoch = None
    completed_epochs = 0

    try:
# PART: TRAIN LOOPS
        for epoch in range(NUM_EPOCHS):
            current_epoch = epoch + 1
            epoch_start = time.time()
            epoch_learning_rate = optimizer.param_groups[0]["lr"]
            model.train()
            train_loss, correct, total = 0.0, 0, 0
            all_train_preds, all_train_labels = [], []

            for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch", leave=False):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                all_train_preds.extend(predicted.cpu().numpy())
                all_train_labels.extend(labels.cpu().numpy())

            avg_train_loss = train_loss / total
            train_acc = 100. * correct / total
            train_dr_recall = recall_score(all_train_labels, all_train_preds, pos_label=1)

# PART: VALIDATION
            model.eval()
            val_loss, correct, total = 0.0, 0, 0
            all_preds, all_labels = [], []

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            avg_val_loss = val_loss / total
            val_acc = 100. * correct / total
            val_dr_recall = recall_score(all_labels, all_preds, pos_label=1)

            val_losses.append(avg_val_loss)
            val_accs.append(val_acc)
            val_dr_recalls.append(val_dr_recall)

            train_losses.append(avg_train_loss)
            train_accs.append(train_acc)
            train_dr_recalls.append(train_dr_recall)

            completed_epochs = epoch + 1

# PART: LR SCHEDULER
            scheduler.step(val_dr_recall)
            print(f"Learning Rate: {epoch_learning_rate:.6f}")
            log_lines.append(f"Learning Rate: {epoch_learning_rate:.6f}")

            epoch_time = time.time() - epoch_start
            m, s = divmod(epoch_time, 60)

            epoch_metrics.append({
                "epoch": epoch + 1,
                "learning_rate": epoch_learning_rate,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "train_dr_recall": train_dr_recall,
                "val_dr_recall": val_dr_recall,
                "epoch_duration_seconds": epoch_time
            })

            line = (f"Epoch [{epoch+1}/{NUM_EPOCHS}] Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% || "
                    f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}% || " 
                    f"Train DR Recall: {train_dr_recall:.4f} | Val DR Recall: {val_dr_recall:.4f} || "
                    f"Time: {int(m)} m {s:.2f} s"
            )

            print(line)
            log_lines.append(line)

            # === Checking for best recall to save model === 
            if (val_dr_recall > best_val_dr_recall) or (val_dr_recall == best_val_dr_recall and val_acc > best_val_acc):
                best_val_dr_recall = val_dr_recall
                best_val_acc = val_acc
                best_epoch = epoch + 1
                best_all_preds = all_preds.copy()
                best_all_labels = all_labels.copy()
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_dr_recall': val_dr_recall,
                }, CHECKPOINT_DIR / "best_final_phase1.pth")
                patience_counter = 0
            else:
                patience_counter += 1

# PART: EARLY STOPPING
            if patience_counter >= PATIENCE:
                print(f"* Early stopping triggered at epoch {epoch+1} (no Val Recall improvement for {PATIENCE} epochs)")
                log_lines.append(f"* Early stopping triggered at epoch {epoch+1} (no Val Recall improvement for {PATIENCE} epochs)")
                break

    # === If training is interrupted ===
    except KeyboardInterrupt:
        message = (
            f"\nTraining interrupted during epoch {current_epoch}.\n"
            f"Completed epochs: {completed_epochs}/{NUM_EPOCHS}\n"
        )
        print(message)
        log_lines.append(message)

        interrupted_path = CHECKPOINT_DIR / "interrupted_final_phase1.pth"

        torch.save({
            "epoch": current_epoch,
            "completed_epochs": completed_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }, interrupted_path)

        print(f"* Saved interrupted checkpoint: {interrupted_path}")
        log_lines.append(f"* Saved interrupted checkpoint: {interrupted_path}\n")

# PART: DOCUMENTATION
    total_time = time.time() - total_start
    h, rem = divmod(total_time, 3600)
    m, s = divmod(rem, 60)

    summary_lines = [
        "========================================",
        "           TRAINING SUMMARY",
        "========================================",
        "",
        f"Device                    : {device}",
        f"Total Epochs              : {NUM_EPOCHS}",
        f"Completed Epochs          : {completed_epochs}",
        f"Best Epoch                : {best_epoch}",
        f"Best Validation DR Recall : {best_val_dr_recall:.6f}",
        f"Total Training Time       : {int(h)} h {int(m)} m {s:.2f} s",
        ""
    ]

    distribution_lines = [
        "========================================",
        "          DATA DISTRIBUTION",
        "========================================",
        "",
        "Train data:",
        str(train_counts),
        "",
        "Validation data:",
        str(val_counts),
        ""
    ]

    print(f"Total Time: {int(h)} h {int(m)} m {s:.2f} s\n")

    evaluation_lines = [
        "========================================",
        "       BEST MODEL EVALUATION",
        "========================================",
        ""
    ]

    if best_all_preds is not None and best_all_labels is not None:
        cm = confusion_matrix(best_all_labels, best_all_preds)
        report = classification_report(
            best_all_labels,
            best_all_preds,
            zero_division=0,
            digits=6
        )

        print("\n=== CONFUSION MATRIX ===")
        print(cm)
        print("\n=== CLASSIFICATION REPORT ===")
        print(report)

        evaluation_lines.extend([
            "CONFUSION MATRIX",
            str(cm),
            "",
            "CLASSIFICATION REPORT",
            report,
            ""
        ])

    else:
        message = "No completed validation results available. Skipping evaluation report."
        print(message)
        evaluation_lines.append(message)

# PART: CURVES REPORT
    if train_accs:
        epochs = range(1, len(train_accs) + 1)
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.plot(epochs, train_accs, label="Train Acc")
        plt.plot(epochs, val_accs, label="Val Acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.ylim(0.0, 100.0)
        plt.title("Train vs Validation Accuracy")
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.plot(epochs, train_losses, label="Train Loss")
        plt.plot(epochs, val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Train vs Validation Loss")
        plt.legend()

        plt.subplot(1, 3, 3)
        plt.plot(epochs, train_dr_recalls, label="Train DR Recall")
        plt.plot(epochs, val_dr_recalls, label="Val DR Recall")
        plt.xlabel("Epoch")
        plt.ylabel("Recall")
        plt.ylim(0.0, 1.0)
        plt.title("Train vs Validation DR Recall")
        plt.legend()

        plt.tight_layout()
        plt.savefig(DOCS_DIR / "training_curves.png")
        plt.close()
    else:
        message = "No completed epochs available. Skipping training curves."
        print(message)
        log_lines.append(message + "\n")

    if epoch_metrics:
        epoch_metrics_df = pd.DataFrame(epoch_metrics)
        epoch_metrics_df.to_csv(DOCS_DIR / "epoch_metrics.csv", index=False)

    training_log = (
        summary_lines
        + ["========================================", "             TRAINING LOG", "========================================", ""]
        + log_lines
        + [""]
        + distribution_lines
        + evaluation_lines
    )

    with open(DOCS_DIR / "training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(training_log))

if __name__ == '__main__':
    main()
