from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[2] / "app" / "main.py"


def test_app_displays_full_image_and_crop_in_gradcam(monkeypatch, sample_png):
    render_image = Mock(wraps=st.image)
    monkeypatch.setattr(st, "image", render_image)
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception, app.exception
    app.file_uploader(key="image_uploader").upload("sample.png", sample_png, "image/png").run()

    full_image = analyze_and_get_gradcam_image(app, render_image)
    assert app.session_state["analysis_result"].roi is None
    with Image.open(BytesIO(sample_png)) as original:
        assert full_image.size == original.size
        assert full_image.tobytes() == original.tobytes()

    app.checkbox(key="crop_enabled").check().run()
    assert not app.exception, app.exception
    assert app.session_state["analysis_result"] is None
    assert [button.proto.disabled for button in app.get("download_button")] == [True]

    cropped_image = analyze_and_get_gradcam_image(app, render_image)
    roi = app.session_state["analysis_result"].roi
    assert roi is not None
    expected_crop = full_image.crop(roi)
    assert cropped_image.size == expected_crop.size
    assert cropped_image.size != full_image.size
    assert cropped_image.tobytes() == expected_crop.tobytes()


def analyze_and_get_gradcam_image(app, render_image):
    assert not app.exception, app.exception
    button = next(button for button in app.button if button.label == "Analyze image")
    assert not button.proto.disabled, (
        f"Analyze image is disabled. App errors were {[error.value for error in app.error]!r}"
    )
    render_image.reset_mock()
    button.click().run()

    assert not app.exception, app.exception
    errors = [error.value for error in app.error]
    assert not errors, f"The app reported {errors!r}"
    assert [button.proto.disabled for button in app.get("download_button")] == [False]

    gradcam_images = [call for call in render_image.call_args_list if call.kwargs.get("caption")]
    assert [call.kwargs["caption"] for call in gradcam_images] == [
        "Analyzed image",
        "Activation map",
        "Grad-CAM overlay",
    ]
    return gradcam_images[0].args[0]
