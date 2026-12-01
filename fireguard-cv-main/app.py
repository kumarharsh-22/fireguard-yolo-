"""
app.py - FireGuard: Computer Vision Fire & Smoke Detection System
Main application entry point orchestrating modular components, state, and UI.
"""

import os
from pathlib import Path
import streamlit as st

# Direct Ultralytics config to workspace to avoid Windows sandbox AppData permission issues
WORKSPACE_DIR = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

# Modular Application Imports
from src.ui_styles import get_command_center_css
from src.utils import init_session_state
from src.inference import get_cached_model
from src.components import (
    render_sidebar,
    render_dashboard_page,
    render_image_detection_page,
    render_model_performance_page,
    render_about_project_page
)

# Page Configuration
st.set_page_config(
    page_title="FireGuard - Hazard Monitoring System",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Dark Command-Center Theme CSS
st.markdown(get_command_center_css(), unsafe_allow_html=True)

def main():
    # Step 1: Initialize Session State once at root
    init_session_state()

    # Step 2: Load and warm-up YOLO model (cached across reruns)
    model = get_cached_model("models/best.pt")
    model_loaded = model is not None

    # Step 3: Render Sidebar and get active navigation route
    app_section = render_sidebar(model_loaded)

    # Step 4: Page Routing
    if app_section == "Dashboard":
        render_dashboard_page(model_loaded)
    elif app_section == "Image Detection":
        render_image_detection_page(model)
    elif app_section == "Model Performance":
        render_model_performance_page()
    elif app_section == "About Project":
        render_about_project_page()

if __name__ == "__main__":
    main()
