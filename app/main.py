import streamlit as st
from pathlib import Path

from views.analysis import render_analysis_page
from views.sidebar import render_sidebar

def main():
    """
    Punkt startowy aplikacji Streamlit
    """
    icon_path = Path(__file__).resolve().parent / "assets" / "icons" / "magnifying_glass.svg"

    st.set_page_config(
        page_title="Skin lesion diagnostics support system",
        page_icon=icon_path,
        layout="wide"
    )

    st.html(Path(__file__).parent / "styles" / "style.css")
    render_sidebar()
    render_analysis_page()

if __name__ == "__main__":
    main()