import streamlit as st

from app.state import on_upload_change
from src.config import MAX_FILE_SIZE_MB,  ALLOWED_FILE_EXTENSIONS

def render_image_upload() -> bytes | None:
    """
    Przygotowuje i wyświetla file uploader
    """
    data = st.file_uploader(
        "Upload a dermoscopic image.",
        type= ALLOWED_FILE_EXTENSIONS,
        max_upload_size= MAX_FILE_SIZE_MB,
        accept_multiple_files= False,
        key="image_uploader",
        on_change=on_upload_change,
        width="stretch"
    )

    if data is None:
        return None

    return data.getvalue()