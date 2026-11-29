from dataclasses import dataclass

import tensorflow as tf
from PIL import Image


@dataclass
class AnalysisResult:

    original_image: Image.Image
    image: Image.Image
    input_tensor: tf.Tensor
    probabilities: dict[str, float]
    roi: tuple[int,int,int,int] | None
    risk_alerts: dict[str, float]
    risk_threshold: float

    @property
    def predicted_class(self) -> str:
        return max(
            self.probabilities,
            key=self.probabilities.get
        )

    @property
    def best_score(self) -> float:
        return self.probabilities[self.predicted_class]

    @property
    def has_risk_alerts(self) -> bool:
        return bool(self.risk_alerts)