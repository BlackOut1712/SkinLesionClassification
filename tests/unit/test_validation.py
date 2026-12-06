from io import BytesIO

import pytest
from PIL import Image

from src import validation
from src.validation import validate_image


def image_bytes(image_format):
    buffer = BytesIO()
    Image.new("RGB", (100, 100)).save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize("image_format", ["JPEG", "PNG"])
def test_valid_image(image_format):
    result = validate_image(image_bytes(image_format))

    assert isinstance(result, Image.Image)
    assert result.format == image_format
    assert result.size == (100, 100)
    assert result.getpixel((99, 99)) == (0, 0, 0)


def test_empty_file():
    with pytest.raises(ValueError, match="uploaded file is empty"):
        validate_image(b"")


def test_invalid_image():
    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        validate_image(b"This is not an image.")


def test_rejects_truncated_png():
    data = image_bytes("PNG")
    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        validate_image(data[:len(data) // 2])


def test_rejects_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported image format"):
        validate_image(image_bytes("GIF"))


def test_rejects_file_over_size_limit(monkeypatch):
    data = image_bytes("PNG")
    monkeypatch.setattr(validation, "MAX_FILE_SIZE_BYTES", len(data) - 1)

    with pytest.raises(ValueError, match="uploaded file is too big"):
        validate_image(data)


def test_rejects_image_over_resolution_limit(monkeypatch):
    monkeypatch.setattr(validation, "MAX_IMAGE_PIXELS", 9_999)

    with pytest.raises(ValueError, match="Image resolution is too big"):
        validate_image(image_bytes("PNG"))
