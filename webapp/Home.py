# Copyright (c) 2026 Franklin

"""
Pages navigation and configuration.
"""

import streamlit as st

# ==========================================================
# Page Configuration
# ==========================================================
st.set_page_config(
    page_title="Diabetic Eye Diseases Screening",
    page_icon="👁️",
    layout="wide",
)

# ==========================================================
# Page Navigation
# ==========================================================
home_page = st.Page(
    "home_page.py",
    title="Home",
    icon=":material/home:",
    default=True
)

how_to_use_page = st.Page(
    "pages/1_How_to_Use.py",
    title="How to Use",
    icon=":material/menu_book:"
)

information_page = st.Page(
    "pages/2_Information.py",
    title="Information",
    icon=":material/info:"
)

navigation = st.navigation([
    home_page,
    how_to_use_page,
    information_page
])

navigation.run()
