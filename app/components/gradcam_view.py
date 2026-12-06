import cv2
import streamlit as st
import numpy as np
from PIL import Image

from streamlit.delta_generator import DeltaGenerator

from app.labels import CLASS_FULL_NAMES
from app.state import GRADCAM_TARGET_KEY


COLORMAPS = {
    "Jet": cv2.COLORMAP_JET,
    "Turbo": cv2.COLORMAP_TURBO,
    "Virdis": cv2.COLORMAP_VIRIDIS,
    "Inferno": cv2.COLORMAP_INFERNO
}

GRADCAM_CAPTION = (
    "Grad-CAM highlights image regions contributing to the selected class score. "
    "It does not provide lesion segmentation or a medical diagnosis."
)


def render_gradcam_controls(
    class_names: list[str],
) -> tuple[str, float, int]:
    """
    Przygotowuje i wyświetla kontrolki sterowania parametrami wizualizacji GradCAM
    """

    target_class = st.selectbox(
        "Target class",
        options=class_names,
        index=None,
        format_func=lambda code: CLASS_FULL_NAMES.get(code, code),
        key=GRADCAM_TARGET_KEY
    )

    alpha = st.slider(
        "Heatmap opacity",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.05,
        key="gradcam_opacity"
    )

    colormap = st.selectbox(
        "Colormap",
        options=list(COLORMAPS.keys()),
        key="gradcam_colormap"
    )

    return target_class, alpha, colormap


def render_gradcam_results(
    image: Image.Image,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    columns: list[DeltaGenerator]
) -> None:
    """
    Wyświetla wizualizacje Grad-CAM (obraz analizowany, mapa ciepła, mapa nałożona na obraz)
    """

    for column, visual, label in zip(
        columns, (image, heatmap, overlay), ("Analyzed image", "Activation map", "Grad-CAM overlay"), strict=True
    ):
        with column:
            st.image(visual, caption=label, width="stretch")