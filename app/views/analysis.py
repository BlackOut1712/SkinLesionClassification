from hashlib import sha256
import streamlit as st
import numpy as np

from app.components.image_uploader import render_image_upload
from app.components.prediction_results import render_prediction_results
from app.components.gradcam_view import render_gradcam_controls, render_gradcam_results, COLORMAPS, GRADCAM_CAPTION
from app.components.image_cropper import render_image_cropper
from app.resources import get_class_names, get_model, get_gradcam
from app.state import get_heatmap, save_heatmap, save_analysis, initialize_state, reset_analysis, get_analysis, get_prepared_upload, save_prepared_upload, PreparedUpload, CROP_ENABLED_KEY
from app.report import render_html_report


from src.services.analysis_service import analyze_image, explain_prediction, prepare_gradcam_visualization, prepare_image

from src.schemas.analysis_result import AnalysisResult
from src.schemas.report_data import GradCamReportData
from src.services.report_service import prepare_report_data


def get_or_generate_heatmap(
    result: AnalysisResult,
    target_class: str,
    class_names: list[str]
) -> np.ndarray:
    """
    Pobiera z sesji mapę ciepła, a jeśli jej tam nie ma to ją generuje i zapisuje
    """
    heatmap = get_heatmap(target_class)
    if heatmap is None:
        with st.spinner("Generating Grad-CAM..."):
            heatmap = explain_prediction(
                result=result,
                gradcam=get_gradcam(),
                target_class=target_class,
                class_names=class_names
            )
        save_heatmap(target_class, heatmap)
    return heatmap

def preview_upload(image_bytes: bytes) -> PreparedUpload:
    """
    Pobiera podgląd zdjęcia z sesji, a jeśli go tam nie ma, to go tworzy i zwraca.
    Podgląd zdjęcia nie obejmuje przycięcia (crop)
    """
    preview = get_prepared_upload()
    if preview is None:
        try:
            image = prepare_image(image_bytes)
            preview = (image, sha256(image_bytes).hexdigest(), None)
        except ValueError as error:
            preview = (None, "", str(error))
        save_prepared_upload(preview)
    return preview

def render_analysis_page() -> None:
    """
    Renderuje główny widok aplikacji i obsługuje interakcje użytkownika.
    """
    initialize_state()

    with st.container(key="top_panels"):
        upload_column, results_column = st.columns([3, 5], gap="medium")
    crop_slot = st.container(key="crop_slot")

    with upload_column, st.container(key="upload_panel", gap="small"):
        st.html(
            '<header class="panel-heading"><h2 id="upload-dermoscopic-image">'
            'Upload dermoscopic image</h2></header>'
        )
        with st.container(key="upload_area"):
            file_column, preview_column = st.columns([4, 3], gap="medium", vertical_alignment="center")
            with file_column:
                image_bytes = render_image_upload()
            image, upload_id, error = (None, "", None) if image_bytes is None else preview_upload(image_bytes)
            with preview_column, st.container(key="image_preview"):
                if image is None:
                    st.html('<div class="empty-state preview-empty">Image preview</div>')
                else:
                    st.image(image, caption=None, width="stretch")
        if error is not None:
            st.error(error)

        can_crop = image is not None and min(image.size) >= 3 and min(image.size) * 700 >= 3 * max(image.size)
        crop_enabled = st.checkbox("Crop image", disabled=not can_crop, key=CROP_ENABLED_KEY)
        roi = None
        if crop_enabled and can_crop:
            with crop_slot, st.container(key="crop_area"):
                st.html('<header class="panel-heading"><h2>Crop image</h2></header>')
                st.caption("Move or resize the square to select the area to analyze.")
                roi = render_image_cropper(image, key=f"crop_{upload_id}")

        result = get_analysis()
        if result is not None and result.roi != roi:
            reset_analysis()

        with st.container(key="upload_actions"):
            report_column, run_column = st.columns(2, gap="small")
            with report_column:
                report_slot = st.empty()
            with run_column:
                analyze = st.button("Analyze image", type="primary", width="stretch", disabled=image is None)
        if analyze:
            run_analysis(image_bytes, roi)

    result = get_analysis()
    with results_column, st.container(key="results_panel", gap="small"):
        render_prediction_results(result)

    with st.container(key="gradcam_panel", gap="medium"):
        gradcam = render_gradcam_section(result)

    report_slot.download_button(
        "Download report",
        data=render_html_report(prepare_report_data(result, gradcam)) if result is not None else "",
        file_name="dermahelp-report.html",
        mime="text/html",
        icon=":material/download:",
        on_click="ignore",
        width="stretch",
        disabled=result is None,
    )


def run_analysis(image_bytes: bytes, roi: tuple[int, int, int, int] | None) -> None:
    """
    Wywołuje analizę obrazu. Wymazuje dane poprzedniej analizy z sesji i zapisuje nowe.
    """
    reset_analysis()
    try:
        with st.spinner("Analyzing image…"):
            class_names = get_class_names()
            result = analyze_image(image_bytes=image_bytes, model=get_model(), class_names=class_names, roi=roi)
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return
    
    save_analysis(result)


def render_gradcam_section(
    result: AnalysisResult | None,
) -> GradCamReportData | None:
    """
    Renderuje sekcje grad-CAM
    """
    
    st.html(
        '<header class="panel-heading"><h2>Model explanation – Grad-CAM</h2>'
        '<p>Visualization of image regions relevant to the model prediction</p></header>'
    )
    if result is None:
        st.html(
            '<div class="empty-state gradcam-empty">'
            '<p>Analyze an image to explore the activation map.</p></div>'
        )
        return None

    with st.container(key="gradcam_grid"):
        controls, *visuals = st.columns([1.05, 1, 1, 1], gap="medium")
    with controls, st.container(key="gradcam_controls"):
        class_names = get_class_names()
        target_class, alpha, colormap = render_gradcam_controls(class_names)

    try:
        heatmap = get_or_generate_heatmap(result, target_class, class_names)
        colored_heatmap, overlay = prepare_gradcam_visualization(
            image=result.image, heatmap=heatmap, alpha=alpha, colormap=COLORMAPS[colormap]
        )
    except ValueError as error:
        st.error(f"Grad-CAM could not be generated. {error}")
        return None

    render_gradcam_results(result.image, colored_heatmap, overlay, visuals)
    st.caption(GRADCAM_CAPTION)
    return GradCamReportData(
        target_class=target_class,
        opacity=alpha,
        colormap=colormap,
        heatmap=colored_heatmap,
        overlay=overlay,
    )