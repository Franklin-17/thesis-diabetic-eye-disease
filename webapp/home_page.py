# Copyright (c) 2026 Franklin

"""
Displays content for Home page, including the classification feature.
"""

import base64
import cv2
import mimetypes
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from utils.preprocessing import crop_fundus_and_pad, CLAHETransform

# ==========================================================
# Constants
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent
PHASE1_MODEL_PATH = BASE_DIR / "checkpoints" / "best_final_phase1.pth"
PHASE2_MODEL_PATH = BASE_DIR / "checkpoints" / "best_final_phase2.pth"
FUNDUS_SAMPLE = BASE_DIR / "assets" / "NoDR_Häggström.png"

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Apply confidence threshold only to DR predictions.
# Low-confidence DR predictions are assigned an Uncertain status instead of proceeding to Phase 2.
CONFIDENCE_THRESHOLD = 0.80

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_AVAILABLE = (PHASE1_MODEL_PATH.exists() and PHASE2_MODEL_PATH.exists())
CLAHE = CLAHETransform()

# ==========================================================
# Result Labels
# ==========================================================
RESULT_NO_DR = "No DR"
RESULT_DR = "DR"
RESULT_DME = "DME"
RESULT_UNCERTAIN = "Uncertain" # status implemented on web exclusively

# ==========================================================
# Custom CSS
# ==========================================================
st.markdown(
    """
    <style>
        /* ---------- Remove top padding ---------- */
        .block-container{
            padding-top:1.5rem;
            padding-bottom:1rem;
        }

        /* ---------- Footer ---------- */
        .footer{
            color:#777777;
            font-size:0.9rem;
        }

        /* ---------- Hide Streamlit Footer ---------- */
        footer{
            visibility:hidden;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("""
    <style>
    div.stButton > button {
        background-color: #f2fafa;
        border-radius: 8px;
        border-color: #d8e8e7;
        padding: 8px 20px;
    }

    div.stButton > button:hover {
        background-color: #dff0ef;
        border-color: #d8e8e7;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================================
# Model Architecture
# ==========================================================
def create_model(num_classes=2):
    """
    Create ConvNeXt Tiny architecture.
    The architecture must be identical to the model used during training.
    """
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)

    return model

# ==========================================================
# Load Checkpoint
# ==========================================================
def load_model(checkpoint_path):
    """
    Load trained checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    model = create_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model

# ==========================================================
# Cache Models
# ==========================================================
@st.cache_resource
def load_models():
    phase1_model = load_model(PHASE1_MODEL_PATH)
    phase2_model = load_model(PHASE2_MODEL_PATH)

    return phase1_model, phase2_model

# ==========================================================
# Image Transform
# ==========================================================
@st.cache_resource
def get_transform():
    transform = transforms.Compose(
        [   transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transform

# ==========================================================
# Load Resources
# ==========================================================
if MODELS_AVAILABLE:
    phase1_model, phase2_model = load_models()
transform = get_transform()

# ==========================================================
# Helper Functions
# ==========================================================
def show_circular_image(image_path, size=170, container=st):
    """
    Display circular image using HTML/CSS.
    """
    if not image_path.exists():
        st.warning(
            f"Image not found: {image_path}"
        )
        return

    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()

    # looking for image extension
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "application/octet-stream"

    container.markdown(
        f"""
        <div style="
            text-align:center;
            width:{size}px;
            height:{size}px;
            border-radius:50%;
            overflow:hidden;
            border:2px solid #eee;
            margin:auto;
        ">
            <img src="data:{mime_type};base64,{encoded}"
                 style="width:100%; height:100%; object-fit:cover;">
        </div>
        """,
        unsafe_allow_html=True
    )

def is_fundus_like(image_np):
    # --- 1. Basic checks ---
    if image_np is None or image_np.ndim != 3:
        return False

    img = image_np.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # --- 2. Retina segmentation (same idea as crop_fundus_and_pad) ---
    _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return False
    
    largest = max(contours, key=cv2.contourArea)

    # Bounding box retina
    x, y, w, h = cv2.boundingRect(largest)

    # Filled contour mask
    mask = np.zeros(gray.shape, dtype=np.uint8)

    cv2.drawContours(
        mask,
        [largest],
        -1,
        255,
        thickness=-1
    )

    mask = mask.astype(bool)

    # --- 3. Compute statistics ONLY inside retina ---
    r = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    b = img[:, :, 2].astype(np.float32)

    r_mean = r[mask].mean()
    g_mean = g[mask].mean()
    b_mean = b[mask].mean()

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat_mean = hsv[:, :, 1][mask].mean()
    brightness = gray[mask].mean()

    # --- 4. Checking for Circular Brightness ---
    cond_brightness = brightness > 33

    # --- 5. Checking for Red Color ---
    red_ratio = r_mean / (r_mean + g_mean + b_mean + 1e-6)
    cond_color = red_ratio > 0.38

    # --- 6. Checking for Saturation ---
    cond_saturation = sat_mean > 20

    # --- 7. Checking for Centerness (Center brighter than border (inside retina ROI)) ---
    roi = gray[y:y+h, x:x+w]
    hh, ww = roi.shape
    center = roi[
        hh//4:3*hh//4,
        ww//4:3*ww//4
    ].mean()

    border = np.concatenate([
        roi[:hh//8, :].ravel(),
        roi[-hh//8:, :].ravel(),
        roi[:, :ww//8].ravel(),
        roi[:, -ww//8:].ravel()
    ]).mean()

    cond_center = center > border

    # --- 8. Combine ---
    score = sum([cond_brightness, cond_color, cond_saturation, cond_center])

    return score == 4   # all 4 must be met

def preprocess_image(pil_image):
    """
    Apply the same preprocessing pipeline used during model training.
    """
    image = crop_fundus_and_pad(pil_image)
    image = CLAHE(image)
    tensor = transform(image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    return tensor

# ==========================================================
# Prediction Pipeline
# ==========================================================
@torch.no_grad()
def predict_pipeline(pil_image):
    """
    Hierarchical classification pipeline.
    Phase 1: No DR  vs DR
    Phase 2: DR     vs DME

    Confidence threshold (0.8) is applied to the Phase 1 DR prediction, 
    following the final experimental configuration used in this study.
    """
    input_tensor = preprocess_image(pil_image)

    # ------------------------------------------------------
    # Phase 1
    # ------------------------------------------------------
    output1 = phase1_model(input_tensor)
    prob1 = torch.softmax(output1, dim=1)[0]
    pred1 = torch.argmax(prob1).item()
    confidence = prob1[pred1].item()

    # ------------------------------------------------------
    # Predicted No DR
    # ------------------------------------------------------
    if pred1 == 0:
        return RESULT_NO_DR

    # ------------------------------------------------------
    # Predicted DR
    # ------------------------------------------------------
    # Confidence below threshold -> Uncertain Status (Web implementation)
    if confidence < CONFIDENCE_THRESHOLD:
        return RESULT_UNCERTAIN

    # ------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------
    output2 = phase2_model(input_tensor)
    pred2 = torch.argmax(output2, dim=1).item()

    if pred2 == 0:
        return RESULT_DR

    return RESULT_DME

# ==========================================================
# Result Information
# ==========================================================
def get_result_info(result):
    information = {
        RESULT_NO_DR: {
            "bg_color": "#C6EFCE",
            "color": "#2E7D32",

            "headline":
            "No signs of diabetic retinopathy detected.",

            "description":
            "No apparent signs of diabetic retinopathy were identified in the uploaded retinal image.",
        },
        RESULT_DR: {
            "bg_color": "#FFC7CE",
            "color": "#C60D14",

            "headline":
            "Possible diabetic retinopathy detected.",

            "description":
            "Signs consistent with diabetic retinopathy were identified in the uploaded retinal image.",
        },
        RESULT_DME: {
            "bg_color": "#FFC7CE",
            "color": "#C60D14",

            "headline":
            "Possible diabetic macular edema detected.",

            "description":
            "This condition may affect central vision if left untreated and requires further medical assessment.",
        },
        RESULT_UNCERTAIN: {
            "bg_color": "#FFEB9C",
            "color": "#9C6500",

            "headline":
            "Prediction confidence is inconclusive.",

            "description":
            "The image could not be classified with sufficient confidence. "
            "Please refer the image for further evaluation by a healthcare professional.",
        }
    }
    return information[result]

def display_result(result):
    info = get_result_info(result)
    colx, coly = st.columns([1, 2])

    with colx:
        st.markdown(
            """
            <div style="
                font-size:32px;
                font-weight:600;
                margin-top:12px;
            ">
                Result:
            </div>
            """,
            unsafe_allow_html=True
        )
    with coly:
        st.markdown(
            f"""
            <h2 style="
                color:{info['color']};
                font-weight:600;
            ">
                {result}
            </h2>
            """,
            unsafe_allow_html=True
        )       

    st.markdown(
        f"""
        <div style="
            background:{info['bg_color']};
            padding:8px;
            border-radius:12px;
        ">

        <p style="
            font-size:18px;
            font-weight:500;
            margin-left:4px;
            margin-bottom:4px;
            color:{info['color']};
        ">
            {info['headline']}
        </p>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <p style="
            margin-top:12px;
        ">
            {info['description']}
        </p>
        """,
        unsafe_allow_html=True,
    )

# ==========================================================
# Header
# ==========================================================
st.title("Diabetic Eye Disease Screening Tool")
st.info("This tool is intended for screening purposes only and does not replace professional diagnosis.")

st.divider()
st.markdown(
        """
        <div style="
            margin-left: 16px;
            margin-bottom: 16px;
        ">
            <b>Upload a color retinal (fundus) image to perform automatic diabetic eye disease screening.</b>
        </div>
        """,
        unsafe_allow_html=True
    )
st.warning("This system is designed for fundus images only. Non-fundus images may lead to invalid results")

# ==========================================================
# Upload Image
# ==========================================================
cola, colb = st.columns([1, 2])

with cola:
    show_circular_image(FUNDUS_SAMPLE, size=170)
    st.markdown(
        """
        <div style="
            text-align: center;
            margin-top: 12px;
            color: gray;
            font-size: 0.85rem;
        ">
            Example of good retinal image
        </div>
        """,
        unsafe_allow_html=True
    )

with colb:
    uploaded_file = st.file_uploader(
        "Upload Fundus Image (jpg/png)",
        type=["jpg", "jpeg", "png"],
    )

# ==========================================================
# Checking Models Availibility
# ==========================================================
if not MODELS_AVAILABLE:
    st.write("")
    st.error(
        "Model **checkpoints** are **not available**. "
        "**Prediction** functionality is currently **disabled**.  \n"
        "Please **download the model** from the link provided in the repository README."
    )

# ==========================================================
# Uploaded Image
# ==========================================================
if uploaded_file is not None:
    st.markdown("---")

    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    col1, col2 = st.columns([1, 1], gap="large")

    # ------------------------------------------------------
    # Left Column
    # ------------------------------------------------------
    with col1:
        valid_image = is_fundus_like(image_np)
        if not valid_image:
            st.markdown(
                """
                <div style="
                    font-size:20px;
                    font-weight:600;
                    margin-bottom:12px;
                ">
                    Invalid Image
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="
                    font-size:20px;
                    font-weight:600;
                    margin-bottom:12px;
                ">
                    Fundus Image
                </div>
                """,
                unsafe_allow_html=True
            )
        st.image(image, use_container_width=True)

    # ------------------------------------------------------
    # Right Column
    # ------------------------------------------------------
    with col2:
        st.markdown(
            """
            <div style="
                font-size:20px;
                font-weight:600;
                margin-bottom:12px;
            ">
                Analysis
            </div>
            """,
            unsafe_allow_html=True
        )
        if not valid_image:
            st.error(
                """
                The uploaded image may not be a valid retinal (fundus) image.

                Please upload a color retinal (fundus) image
                before performing screening.
                """
            )
        else:
            if MODELS_AVAILABLE:
                analyze = st.button(
                    "Analyze",
                    use_container_width=False,
                )
                if analyze:
                    with st.spinner(
                        "Analyzing retinal image..."    # "Running hierarchical classification..."
                    ):
                        result = predict_pipeline(image)

                    display_result(result)
            else:
                st.error(
                    "Prediction is unavailable because model "
                    "checkpoints have not been provided."
                )

# ==========================================================
# Footer
# ==========================================================
st.divider()

st.markdown(
    """
    <div class="footer">
        See the <b>How to Use</b> page for usage guidelines.<br><br>
    </div>

    """,
    unsafe_allow_html=True,
)

# ---------- IMAGE CREDITS ----------
st.markdown(
    """
    <div style="
        color: #808080;
        font-size: 11px;
        line-height: 1.25;
    ">
        <p style="margin: 0 0 3px 0; font-weight: 600;">
            IMAGE CREDITS
        </p>
        <p style="margin: 0;">
            Fundus photograph: Mikael Häggström (2014),
            <i>Fundus photograph of normal left eye</i>.
        </p>
        <p style="margin: 0;">
            Source:
            <a href="https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg"
               target="_blank">
                Wikimedia Commons
            </a>.
            Licensed under
            <a href="https://creativecommons.org/publicdomain/zero/1.0/"
               target="_blank">
                Creative Commons CC0 1.0 Universal Public Domain Dedication
            </a>.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
