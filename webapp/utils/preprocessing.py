# Copyright (c) 2026 Franklin

"""
Provides image preprocessing utilities for fundus images, including
fundus cropping, square padding, and CLAHE-based contrast enhancement.
"""

import cv2
import numpy as np
from PIL import Image, ImageOps

def crop_fundus_and_pad(pil_img):
    """
    Crop the fundus region using thresholding and the largest contour,
    then pad the cropped image to obtain a square aspect ratio.

    Args:
        pil_img: Input fundus image as a PIL Image in RGB mode.

    Returns:
        A square PIL Image with black padding where necessary.
    """

    # Convert PIL → NumPy (RGB) → OpenCV (BGR)
    np_img = np.array(pil_img)[:, :, ::-1]

    # Grayscale + threshold to find mask
    gray = cv2.cvtColor(np_img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    # Find largest contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        cropped = np_img[y:y+h, x:x+w]
    else:
        cropped = np_img

    # Back to RGB, then PIL
    cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    pil_cropped = Image.fromarray(cropped)

    # Pad to square
    w, h = pil_cropped.size
    size = max(w, h)
    pad_w = (size - w) // 2
    pad_h = (size - h) // 2
    padding = (pad_w, pad_h, size - w - pad_w, size - h - pad_h)

    padded = ImageOps.expand(pil_cropped, padding, fill=(0, 0, 0))
    return padded

class CLAHETransform:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to the L channel of an image in the LAB color space.

    Args:
        clip_limit: Threshold for limiting contrast amplification.
        tile_grid_size: Size of the grid used for local histogram
            equalization.
    """

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        """
        Apply CLAHE to the input RGB image and return the enhanced image.

        Args:
            img: Input image as a PIL Image in RGB mode.

        Returns:
            A contrast-enhanced PIL Image in RGB mode.
        """
        
        np_img = np.array(img)                                                          # Convert PIL → NumPy array
        lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)                                   # Convert RGB image → LAB color space
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        cl = clahe.apply(l)                                                             # Apply CLAHE to L channel
        limg = cv2.merge((cl, a, b))                                                    # Merge  
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)                                   # Convert back to RGB
        return Image.fromarray(final)
