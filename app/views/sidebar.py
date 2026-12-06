import streamlit as st
from base64 import b64encode
from pathlib import Path

from app.labels import CLASS_FULL_NAMES, DISCLAIMER


@st.dialog("Lesion atlas", width="medium")
def show_lesion_atlas() -> None:
    """
    Wyświetla okienko pop-up z obsługiwanymi przez model klasami 
    """
    st.caption("Classes used by the HAM10000 model.")
    for code, name in CLASS_FULL_NAMES.items():
        st.markdown(f"`{code}` · {name}")


@st.dialog("How to use?", width="medium")
def show_instructions() -> None:
    """
    Wyświetla okienko pop-up z instrukcją użytkowania aplikacji
    """
    st.markdown(
        "1. Upload a dermoscopic image in JPEG or PNG format.\n"
        "2. Use **Crop image** to select a square region if needed.\n"
        "3. Select **Analyze image** to see the model scores for all seven classes.\n"
        "4. Choose a target class, opacity and colormap to explore Grad-CAM.\n"
        "5. Select **Download report** to save the scores and current visualization."
    )
    st.caption(DISCLAIMER)


def render_sidebar() -> None:
    """
    Wyświetla panel boczny strony i obsługuje interakcje użytkownika z nim
    """
    with st.sidebar:
        icon_path = Path(__file__).resolve().parents[1] / "assets" / "icons" / "magnifying_glass.svg"
        icon_data = b64encode(icon_path.read_bytes()).decode("ascii")

        st.html(
            '<div class="brand">'
            '<div class="brand-title">'
            f'<img src="data:image/svg+xml;base64,{icon_data}" width="40" height="40" alt="">'
            '<h1>DermaHelp</h1>'
            '</div>'
            '<p>Skin lesion diagnostics <br> support system</p>'
            '</div>'
        )

        with st.container(key="workspace_nav"):
            st.html('<h2 class="sidebar-label">Workspace</h2>')

            icon_path2 = Path(__file__).resolve().parents[1] / "assets" / "icons" / "image_analysis.svg"
            icon_data2 = b64encode(icon_path2.read_bytes()).decode("ascii")

            st.html(
                '<a class="active-nav" href="#upload-dermoscopic-image" aria-current="page">'
                f'<img src="data:image/svg+xml;base64,{icon_data2}" width="12" height="12" alt="">'
                'Image analysis</a>'
            )
            if st.button("Lesion atlas", icon=":material/menu_book:", width="stretch", key="nav_atlas"):
                show_lesion_atlas()
            if st.button("How to use?", icon=":material/help_outline:", width="stretch", key="nav_help"):
                show_instructions()

        st.html(
            '<section class="model-info"><h2 class="sidebar-label">Model information</h2>'
            '<dl><dt>Architecture</dt><dd>EfficientNet-B0</dd>'
            '<dt>Training dataset</dt><dd>HAM10000</dd>'
            '<dt>Explanation method</dt><dd>Grad-CAM</dd></dl></section>'
        )

        st.html(
            '<footer class="sidebar-footer"><span aria-hidden="true">⚠</span>'
            f'<p>{DISCLAIMER}</p><small>Engineering thesis · 2026</small></footer>'
        )
