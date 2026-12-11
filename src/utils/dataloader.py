# Copyright (c) 2026 Franklin

"""
Provides a function to create training and validation DataLoaders
using separate datasets and image transformations.
"""

from torch.utils.data import DataLoader
from src.datasets.fundus_dataset import FundusDataset

def get_dataloaders(
    train_csv, val_csv, img_dir,
    transform_train, transform_val,
    batch_size, num_workers
):
    train_dataset = FundusDataset(train_csv, img_dir, transform=transform_train)
    val_dataset = FundusDataset(val_csv, img_dir, transform=transform_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader
