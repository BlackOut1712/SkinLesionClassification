import streamlit as st
from html import escape

from src.schemas.analysis_result import AnalysisResult

from app.labels import CLASS_FULL_NAMES, RISK_MESSAGES 


def render_prediction_results(result: AnalysisResult | None) -> None:
    "Przygotowuje i wyświetla panel z wynikami klasyfikacji"
    st.html(
        '<header class="panel-heading"><h2>Classification results</h2>'
        '<p>Model prediction for the uploaded image</p></header>'
    )
    if result is None:
        st.html(
            '<div class="empty-state results-empty">'
            '<p>Analyze an image to see the classification results.</p></div>'
        )
        return

    predicted_class = result.predicted_class
    title = escape(CLASS_FULL_NAMES.get(predicted_class, predicted_class))
    st.html(
        f'<div class="prediction"><span>Predicted class</span><strong>{title}</strong></div>'
    )

    rows = []
    for code, score in sorted(result.probabilities.items(), key=lambda item: item[1], reverse=True):
        label = escape(code)
        full_name = escape(CLASS_FULL_NAMES.get(code, code), quote=True)
        highlight = " score-leading" if code == predicted_class else ""
        percent = f"{score:.1%}"
        rows.append(
            f'<li class="score-row{highlight}" title="{full_name}">'
            f'<span class="score-code">{label}</span>'
            f'<span class="score-track" aria-hidden="true"><span style="width:{score:.3%}"></span></span>'
            f'<span class="score-value">{percent}</span></li>'
        )

    st.html(f'<ul class="scores" aria-label="Softmax scores by class">{"".join(rows)}</ul>')
    for code in result.risk_alerts:
        st.warning(RISK_MESSAGES[code], icon=":material/warning:")
