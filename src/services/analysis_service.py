import tensorflow as tf
import numpy as np
from PIL import Image

from src.config import RISK_THRESHOLD
from src.gradcam import generate_heatmap
from src.validation import validate_image
from src.preprocessing import preprocess_image, crop_image
from src.inference import predict
from src.schemas.analysis_result import AnalysisResult
from src.visualization import colorize_heatmap, overlay_heatmap
from src.risk_assessment import assess_risk



def analyze_image(
    image_bytes: bytes,
    model: tf.keras.Model,
    class_names: list[str],
    roi: tuple[int, int, int, int] | None = None
) -> AnalysisResult:
    """
    Przeprowadza cały proces analizy obrazu, od walidacji, przez preprocessing, po predykcję i ocenę ryzyka.
    Zwraca wyniki zagregowane w obiekcie AnalysisResult.
    """

    original_image = validate_image(image_bytes)

    image = crop_image(original_image, roi) if roi is not None else original_image

    image_tensor = preprocess_image(image)

    probabilities = predict(
        model,
        image_tensor,
        class_names
    )

    risk_alerts = assess_risk(probabilities)

    return AnalysisResult(
        original_image=original_image,
        image=image,
        input_tensor=image_tensor,
        probabilities=probabilities,
        roi=roi,
        risk_alerts=risk_alerts,
        risk_threshold=RISK_THRESHOLD
    )

def explain_prediction(
    result: AnalysisResult,
    gradcam,
    target_class: str,
    class_names: list[str]
) -> np.ndarray:
    """
    Wywołuje generację mapy istotności dla analizowanego obrazu i klasy.
    """

    class_idx = class_names.index(target_class)

    return generate_heatmap(
        gradcam=gradcam,
        input_tensor=result.input_tensor,
        class_idx=class_idx
    )

def prepare_gradcam_visualization(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float,
    colormap: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Przygotowuje wizualizację mapy istotności.
    Koloruję mapę i nakłada ją na obraz.
    Zwraca oba wygenerowane obrazy.
    """

    colored_heatmap = colorize_heatmap(
        heatmap=heatmap,
        target_size=image.size,
        colormap=colormap
    )

    overlay = overlay_heatmap(
        image=image,
        colored_heatmap=colored_heatmap,
        alpha=alpha
    )

    return colored_heatmap, overlay

def prepare_image(image_bytes: bytes) -> Image.Image:
    """
    Wywołuje walidację zdjęcia. Zapewnia dostęp 
    do walidacji z warstwy logiki biznesowej.
    """
    return validate_image(image_bytes)