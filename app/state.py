"""
Moduł odpowiadający za zarządzanie stanem sesji użytkownika. 
"""



import streamlit as st
import numpy as np
from PIL import Image

from src.schemas.analysis_result import AnalysisResult

CROP_ENABLED_KEY = "crop_enabled"
GRADCAM_TARGET_KEY = "gradcam_target_class"

#Initialization

def initialize_state() -> None:
    defaults = {
        "analysis_result": None,
        "heatmaps": {}
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

#Analysis

def save_analysis(result: AnalysisResult) -> None:
    st.session_state.analysis_result = result
    st.session_state.heatmaps = {}
    st.session_state[GRADCAM_TARGET_KEY] = result.predicted_class



def get_analysis() -> AnalysisResult | None:
    return st.session_state.analysis_result


def reset_analysis() -> None:
    st.session_state.analysis_result = None
    st.session_state.heatmaps = {}

#Heatmap

def get_heatmap(class_name: str) -> np.ndarray | None:
    return st.session_state.heatmaps.get(class_name)

def save_heatmap(
    class_name: str,
    heatmap: np.ndarray
) -> None:

    st.session_state.heatmaps[class_name] = heatmap

#Upload
PreparedUpload = tuple[Image.Image | None, str, str | None]

def get_prepared_upload() -> PreparedUpload | None:
    return st.session_state.get("prepared_upload")


def save_prepared_upload(upload: PreparedUpload) -> None:
    st.session_state.prepared_upload = upload

def reset_upload() -> None:
    reset_analysis()
    st.session_state.pop("prepared_upload", None)
    st.session_state.pop(CROP_ENABLED_KEY, None)

#ImageUpload    
def on_upload_change() -> None:
    reset_analysis()
    st.session_state.pop("prepared_upload", None)
    st.session_state.pop("crop_enabled", None)