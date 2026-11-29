from PIL import Image
from streamlit_cropper import st_cropper


def render_image_cropper(
    image: Image.Image
) -> tuple[int, int, int, int]:

    box = st_cropper(
        image,
        aspect_ratio=(1, 1),
        realtime_update=True,
        return_type="box"
    )

    return (
        int(box["left"]),
        int(box["top"]),
        int(box["left"] + box["width"]),
        int(box["top"] + box["height"])
    )