from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class GradCamReportData:
    target_class: str
    opacity: float
    colormap: str
    heatmap: np.ndarray
    overlay: np.ndarray


@dataclass(frozen=True)
class ReportData:
    predicted_class: str
    scores: tuple[tuple[str, float], ...]
    risk_alert_classes: tuple[str, ...]
    image: Image.Image
    is_cropped: bool
    gradcam: GradCamReportData | None
