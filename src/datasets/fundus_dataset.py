# Copyright (c) 2026 Franklin

"""
Reads the csv file
Loads each .jpg from dataset folder
Applies transform if given 
"""

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class FundusDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_name = self.annotations.iloc[index, 0]      # 'id_code'
        label = int(self.annotations.iloc[index, 1])    # 'diagnosis'
        img_path = os.path.join(self.img_dir, img_name)
        assert os.path.isfile(img_path), f"Image not found: {img_path}"
        with Image.open(img_path) as img:
            image = img.convert("RGB")                  # PIL Image, mode RGB

        if self.transform:
            image = self.transform(image)

        return image, label
    
    def __repr__(self):                                 # For debugging/logging
        return f"{self.__class__.__name__}(Samples={len(self)})"
