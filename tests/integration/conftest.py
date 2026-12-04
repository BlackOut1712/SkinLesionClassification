from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from src.model_loader import load_class_names, load_gradcam, load_model, validate_model


@pytest.fixture(scope="session")
def model_and_classes():
    model, classes = load_model(), load_class_names()
    validate_model(model, classes)
    return model, classes


@pytest.fixture(scope="session")
def gradcam(model_and_classes):
    model, _ = model_and_classes
    return load_gradcam(model)


@pytest.fixture
def sample_png():
    image = Image.new("RGB", (112, 80), (201, 168, 141))
    draw = ImageDraw.Draw(image)
    draw.ellipse((25, 17, 81, 64), fill=(93, 52, 48))
    draw.ellipse((38, 29, 68, 51), fill=(132, 87, 67))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
