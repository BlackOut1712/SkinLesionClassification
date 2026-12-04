import pytest

from src.config import CLASS_NAMES_PATH, MODEL_PATH
from src.model_loader import load_class_names, load_model


@pytest.mark.parametrize(
    ("loader", "filename", "message"),
    [
        (load_model, MODEL_PATH.name, "Model cannot be loaded"),
        (load_class_names, CLASS_NAMES_PATH.name, "Class names cannot be loaded"),
    ],
)
def test_missing_artifact_reports_loading_error(loader, filename, message, tmp_path):
    path = tmp_path / filename

    with pytest.raises(ValueError, match=message):
        loader(path)
