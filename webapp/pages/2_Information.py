# Copyright (c) 2026 Franklin

"""
Displays information about the diseases and the app.
"""

import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

# ---------- CUSTOM CSS ----------
st.markdown(
    """
    <style>

        /* ---------- Remove top padding ---------- */
        .block-container{
            padding-top:1.5rem;
            padding-bottom:1.5rem;
        }

    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- TITLE ----------
st.title("Information")

st.markdown("<br>", unsafe_allow_html=True)

# ---------- ABOUT APPLICATION ----------
st.markdown(
    """
    <div style="
        background-color:#f9fafb;
        padding:20px;
        border-radius:12px;
        border:1px solid #eee;
        margin-bottom:20px;
    ">
    <h3>About the Application</h3>
    <p>
    This application is designed to <b>assist</b> in the <b>screening of diabetic eye conditions</b> 
    using retinal (fundus) images. It provides an initial assessment to help identify 
    possible signs of <b>diabetic retinopathy (DR)</b> and <b>diabetic macular edema (DME)</b>.
    </p>
    <p>
    The system provides preliminary classification results for research and screening purposes.
    It is not intended to replace professional medical evaluation or diagnosis.
    </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------- CONDITIONS ----------
st.markdown(
    """
    <div style="
        background-color:#f9fafb;
        padding:20px;
        border-radius:12px;
        border:1px solid #eee;
        margin-bottom:20px;
    ">
    <h3>Detected Conditions</h3>

    <p>
        <span style="font-size:22px; font-weight:700; color:#16a34a;">
            No DR
        </span><br>
        No signs of diabetic retinopathy are identified by the model in the retinal image.
    </p>

    <p>
        <span style="font-size:22px; font-weight:700; color:#d9534f;">
            DR
        </span><br>
        The model classifies the image as diabetic retinopathy (non-DME).<br>
        Common signs include microaneurysms, small hemorrhages, exudates, and other retinal abnormalities.<br>
        If not detected early, it may lead to vision impairment.
    </p>

    <p>
        <span style="font-size:22px; font-weight:700; color:#d9534f;">
            DME
        </span><br>
        The model classifies the image as diabetic macular edema (DME).<br>
        A condition where fluid accumulates in the macula, the central part of the retina responsible for sharp vision.<br>
        This may cause blurred or distorted central vision and, if left untreated, can lead to significant vision loss.
    </p>

    <p>
        <span style="font-size:22px; font-weight:700; color:#f9a825;">
            Uncertain
        </span><br>
        The system is unable to provide a confident prediction for the given image.<br>
        This result should not be used as a basis for clinical decision-making.<br>
        Further evaluation by a qualified medical professional is strongly recommended.
    </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------- EXAMPLE IMAGES ----------
st.markdown(
    """
    <div style="
        background-color:#f9fafb;
        padding:20px;
        border-radius:12px;
        border:1px solid #eee;
        margin-bottom:20px;
    ">
    <h3>Example Fundus Images</h3>
    </div>
    """,
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.image(ASSETS_DIR / "NoDR_IDRiD_190.jpg", use_container_width=True)
    st.markdown(
        "<p style='text-align:center; font-size:18px; font-weight:600; color:#16a34a;'>No DR</p>",
        unsafe_allow_html=True
    )

with col2:
    st.image(ASSETS_DIR / "DR_IDRiD_013.jpg", use_container_width=True)
    st.markdown(
        "<p style='text-align:center; font-size:18px; font-weight:600; color:#d9534f;'>DR</p>",
        unsafe_allow_html=True
    )

with col3:
    st.image(ASSETS_DIR / "DME_IDRiD_016.jpg", use_container_width=True)
    st.markdown(
        "<p style='text-align:center; font-size:18px; font-weight:600; color:#d9534f;'>DME</p>",
        unsafe_allow_html=True
    )

# ---------- NOTES ----------
st.markdown(
    """
    <div style="
        background-color:#fff7ed;
        padding:20px;
        border-radius:12px;
        border:1px solid #fed7aa;
    ">
    <h3>Important Notes</h3>
    <ul>
        <li>This tool is intended for <b>screening purposes only</b>.</li>
        <li>Results do <b>not replace professional medical diagnosis</b>.</li>
        <li>Clinical interpretation should be performed by qualified medical professionals.</li>
    </ul>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------- IMAGE CREDITS ----------
st.divider()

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
            Fundus images: Indian Diabetic Retinopathy Image Dataset
            (IDRiD), Porwal et al. (2018).
        </p>
        <p style="margin: 0;">
            Used under the
            <a href="https://creativecommons.org/licenses/by/4.0/"
               target="_blank">
                Creative Commons Attribution 4.0 International (CC BY 4.0)
            </a>
            license.
        </p>
        <p style="margin: 0;">
            Dataset DOI:
            <a href="https://doi.org/10.21227/H25W98"
               target="_blank">
                10.21227/H25W98
            </a>.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
