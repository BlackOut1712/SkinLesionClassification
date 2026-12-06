import pytest
import tensorflow as tf
from PIL import Image

from src.config import IMAGE_SIZE, NUM_CHANNELS
from src.preprocessing import crop_image, preprocess_image


def test_output_shape():
    image = Image.new("RGB", (1000, 500))
    result = preprocess_image(image)
    assert result.shape == (1, *IMAGE_SIZE, NUM_CHANNELS)


def test_output_dtype():
    image = Image.new("RGB", (1000, 500))
    result = preprocess_image(image)
    assert result.dtype == tf.float32


def test_grayscale_conversion():
    image = Image.new("L", IMAGE_SIZE)
    result = preprocess_image(image)
    assert result.shape == (1, *IMAGE_SIZE, NUM_CHANNELS)


def test_pixel_range():
    color = (0, 128, 255)
    image = Image.new("RGB", IMAGE_SIZE, color=color)
    result = preprocess_image(image)
    assert float(tf.reduce_min(result)) >= 0
    assert float(tf.reduce_max(result)) <= 255

    expected = tf.broadcast_to(tf.constant(color, dtype=tf.float32), result.shape)
    tf.debugging.assert_near(result, expected)


def test_crop_preserves_selected_pixels_and_original_image():
    image = Image.new("RGB", (12, 8))
    image.putpixel((3, 2), (25, 50, 75))

    cropped = crop_image(image, (3, 2, 12, 8))

    assert cropped.size == (9, 6)
    assert cropped.getpixel((0, 0)) == (25, 50, 75)
    assert image.size == (12, 8)


@pytest.mark.parametrize("roi", [(-1, 0, 4, 4), (0, 0, 13, 8), (2, 2, 2, 4), (0, 4, 2, 3)])
def test_crop_rejects_invalid_coordinates(roi):
    with pytest.raises(ValueError, match="Invalid ROI coordinates"):
        crop_image(Image.new("RGB", (12, 8)), roi)
