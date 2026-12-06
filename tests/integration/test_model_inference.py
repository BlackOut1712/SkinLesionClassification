import numpy as np
import tensorflow as tf

from app.labels import CLASS_FULL_NAMES
from src.config import IMAGE_SIZE, NUM_CHANNELS, NUM_CLASSES
from src.inference import predict


def test_saved_model_predicts_a_score_for_every_class(model_and_classes):
    model, class_names = model_and_classes
    image_tensor = tf.zeros((1, *IMAGE_SIZE, NUM_CHANNELS), dtype=tf.float32)
    result = predict(model, image_tensor, class_names)

    probabilities = list(result.values())
    assert list(result) == class_names
    assert set(result) == set(CLASS_FULL_NAMES)
    assert len(probabilities) == NUM_CLASSES
    assert np.all(np.isfinite(probabilities))
    assert all(0 <= probability <= 1 for probability in probabilities)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-5)
