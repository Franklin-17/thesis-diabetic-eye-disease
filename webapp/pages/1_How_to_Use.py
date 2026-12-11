# Copyright (c) 2026 Franklin

"""
Displays instructions for using the diabetic eye disease classification app.
"""

import streamlit as st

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
st.title("How to Use")

st.markdown(
"""
Follow these steps to analyze a retinal (fundus) image using this application:
"""
)

# ---------- STEPS ----------
st.markdown(
    """
    <div style="
        background-color:#f9fafb;
        padding:20px;
        border-radius:12px;
        border:1px solid #eee;
        margin-bottom:20px;
    ">
    <h3>Steps</h3>
    <ol>
        <li>Upload a retinal (fundus) image in JPG or PNG format.</li>
        <li>Click the <b>Analyze</b> button.</li>
        <li>Wait for the system to process the image.</li>
        <li>View the result displayed on the screen.</li>
    </ol>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------- RESULT EXPLANATION ----------
st.markdown(
    """
    <div style="
        background-color:#f9fafb;
        padding:20px;
        border-radius:12px;
        border:1px solid #eee;
        margin-bottom:20px;
    ">
    <h3>Understanding the Results</h3>

    <p>
        <span style="font-size:22px; font-weight:700; color:#16a34a;">
            No DR
        </span><br>
        The image is classified as No DR by the model.
    </p>

    <p>
        <span style="font-size:22px; font-weight:700; color:#d9534f;">
            DR
        </span><br>
        The image is classified as DR by the model.
    </p>

    <p>
        <span style="font-size:22px; font-weight:700; color:#d9534f;">
            DME
        </span><br>
        The image is classified as DME by the model.
    </p>

    <p>
        <span style="font-size:22px; font-weight:700; color:#f9a825;">
            Uncertain
        </span><br>
        The system is unable to provide a confident prediction.
    </p>
    </div>
    """,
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
    <h3>Notes</h3>
    <ul>
        <li>A <b>clear and focused image</b> is required for accurate analysis.</li>
        <li><b>Poor image quality</b> may affect the prediction results.</li>
        <li>This tool is intended for <b>screening purposes only</b>.</li>
        <li>It does <b>not replace professional medical diagnosis</b>.</li>
    </ul>
    </div>
    """,
    unsafe_allow_html=True
)
