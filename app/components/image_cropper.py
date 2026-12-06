from PIL import Image
from streamlit_cropper import st_cropper


def render_image_cropper(
    image: Image.Image,
    key: str
) -> tuple[int, int, int, int]:
    """
    Przygotowuje i wyświetla cropper do pobierania obszaru zainteresowania ze zdjęcia
    """


    box = st_cropper(
        image,
        aspect_ratio=None,
        realtime_update=True,
        return_type="box",
        box_color="#d75c00",
        key=key,
    )

    return (
        int(box["left"]),
        int(box["top"]),
        int(box["left"] + box["width"]),
        int(box["top"] + box["height"])
    )