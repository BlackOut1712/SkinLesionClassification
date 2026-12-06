from io import BytesIO
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[2] / "app" / "main.py"
ANALYSIS_TIME_LIMIT_SECONDS = 10.0
WARM_RUNS = 10


@pytest.mark.parametrize(
    ("shape", "image_format"),
    [
        pytest.param((450, 600, 3), "JPEG", id="jpeg-600x450"),
        pytest.param((2160, 3840), "PNG", id="png-3840x2160"),
    ],
)
def test_single_image_analysis_within_time_limit(shape, image_format):
    analysis_time_limit = ANALYSIS_TIME_LIMIT_SECONDS
    assert isfinite(analysis_time_limit) and analysis_time_limit > 0, (
        "ANALYSIS_TIME_LIMIT_SECONDS must be a positive, finite number of seconds."
    )

    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, shape, dtype=np.uint8))
    with BytesIO() as buffer:
        image.save(buffer, format=image_format)
        image_bytes = buffer.getvalue()

    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(
        str(APP_PATH), default_timeout=max(60, analysis_time_limit + 5)
    ).run()
    assert not app.exception, app.exception

    extension = image_format.lower()
    app.file_uploader(key="image_uploader").upload(
        f"sample.{extension}", image_bytes, f"image/{extension}"
    ).run()

    first = measure_analysis(app)
    warm = [measure_analysis(app) for _ in range(WARM_RUNS)]
    slowest = max(first, *warm)
    summary = (
        f"{image_format} {image.width}x{image.height}, first {first:.3f}s, "
        f"warm median {median(warm):.3f}s, warm max {max(warm):.3f}s, "
        f"limit {analysis_time_limit:.3f}s"
    )
    print(summary)
    assert slowest <= analysis_time_limit, (
        f"Slowest analysis took {slowest:.3f}s. {summary}"
    )


def measure_analysis(app):
    assert not app.exception, app.exception
    errors = [error.value for error in app.error]
    assert not errors, f"The app reported {errors!r}"
    button = next(button for button in app.button if button.label == "Analyze image")
    assert not button.proto.disabled

    started = perf_counter()
    button.click().run()
    elapsed = perf_counter() - started

    assert not app.exception, app.exception
    errors = [error.value for error in app.error]
    assert not errors, f"The app reported {errors!r}"
    assert app.session_state["analysis_result"] is not None
    assert app.session_state["heatmaps"], "Grad-CAM was not generated."
    assert [button.proto.disabled for button in app.get("download_button")] == [False]
    return elapsed
