import re
from base64 import b64decode
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from app.labels import CLASS_FULL_NAMES, DISCLAIMER
from app.report import render_html_report
from src.schemas.report_data import GradCamReportData
from src.services.analysis_service import analyze_image, explain_prediction, prepare_gradcam_visualization
from src.services.report_service import prepare_report_data


@pytest.mark.parametrize(
    ("roi", "expected_size", "image_label"),
    [(None, (112, 80), "Original image"), ((20, 15, 85, 66), (65, 51), "Analyzed crop")],
)
def test_image_to_gradcam_and_html_report(
    model_and_classes, gradcam, sample_png, roi, expected_size, image_label
):
    model, class_names = model_and_classes
    result = analyze_image(sample_png, model, class_names, roi)
    assert result.original_image.size == (112, 80)
    assert result.image.size == expected_size
    assert result.roi == roi
    assert result.best_score == max(result.probabilities.values())
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    heatmap = explain_prediction(result, gradcam, result.predicted_class, class_names)
    assert heatmap.ndim == 2 and heatmap.size > 0
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    colored_heatmap, overlay = prepare_gradcam_visualization(
        result.image, heatmap, alpha=0.35, colormap=cv2.COLORMAP_TURBO
    )
    assert colored_heatmap.shape == overlay.shape == (*reversed(expected_size), 3)
    assert colored_heatmap.dtype == overlay.dtype == np.uint8

    gradcam_data = GradCamReportData(result.predicted_class, 0.35, "Turbo", colored_heatmap, overlay)
    report = prepare_report_data(result, gradcam_data)
    assert report.scores[0] == (result.predicted_class, result.best_score)
    html = render_html_report(report)
    assert DISCLAIMER in html
    assert f"<strong>{CLASS_FULL_NAMES[result.predicted_class]}</strong>" in html
    assert f"<figcaption>{image_label}</figcaption>" in html
    assert "Turbo · 35% opacity" in html
    assert "Grad-CAM overlay" in html
    assert html.count("<th scope='row'>") == len(class_names)

    embedded_images = re.findall(r'data:image/jpeg;base64,([A-Za-z0-9+/=]+)', html)
    assert len(embedded_images) == 3
    for data in embedded_images:
        with Image.open(BytesIO(b64decode(data))) as image:
            assert image.size == expected_size
            image.verify()
