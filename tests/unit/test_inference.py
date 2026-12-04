from unittest.mock import Mock

import pytest
import tensorflow as tf

from src.inference import predict


def test_predict_maps_scores_to_classes_in_model_order():
    image_batch = tf.zeros((1, 2, 2, 3))
    model = Mock(return_value=tf.constant([[0.25, 0.75]]))

    scores = predict(model, image_batch, ["nv", "mel"])

    model.assert_called_once_with(image_batch, training=False)
    assert list(scores.items()) == [("nv", 0.25), ("mel", 0.75)]


def test_predict_rejects_mismatched_label_count():
    model = Mock(return_value=tf.constant([[0.25, 0.75]]))

    with pytest.raises(ValueError):
        predict(model, tf.zeros((1, 2, 2, 3)), ["nv"])
