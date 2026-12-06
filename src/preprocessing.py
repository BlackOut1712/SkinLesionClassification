import numpy as np
import tensorflow as tf

from PIL import Image

from src.config import (
    IMAGE_SIZE
)

def crop_image(
    image: Image.Image,
    roi: tuple[int, int, int, int]
) -> Image.Image:
    """
    Przycina obraz według podanego obszaru zainteresowania roi.
    """

    left, top, right, bottom = roi

    if not (
        0 <= left < right <= image.width
        and 0 <= top < bottom <= image.height
    ):
        raise ValueError("Invalid ROI coordinates.")

    return image.crop(roi)

def preprocess_image(image: Image.Image) -> tf.Tensor:
    """
    Przeprowadza wstępne przetwarzanie obrazu, dostosowując go do wejścia modelu
    """
    image = image.convert("RGB")

    image_tensor = tf.convert_to_tensor(
        np.asanyarray(image),
        dtype=tf.float32
    )

    image_tensor = tf.image.resize(
        image_tensor,
        IMAGE_SIZE,
    )

    image_tensor = tf.expand_dims(image_tensor, axis=0)

    return image_tensor