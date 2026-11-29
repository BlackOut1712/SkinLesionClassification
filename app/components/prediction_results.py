import streamlit as st
import pandas as pd

from src.schemas.analysis_result import AnalysisResult

CLASS_FULL_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

RISK_MESSAGES = {
    "mel": "Elevated melanoma score.",
    "bcc": "Elevated basal cell carcinoma score.",
    "akiec": (
        "Elevated actinic keratosis / "
        "intraepithelial carcinoma score."
    )
}


def render_prediction_results(
    results: AnalysisResult
) -> None:

    predicted_class=results.predicted_class
    best_score = results.best_score

    with st.container(border=True):

        st.subheader("Classification results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted class",
                predicted_class.upper()
            )

            st.caption(CLASS_FULL_NAMES[predicted_class])

        with col2:
            st.metric(
                "Softmax score",
                f"{best_score:.1%}"
            )

        st.divider()

        results_df = pd.DataFrame(
            results.probabilities.items(),
            columns=["Class", "Score"]
        )

        results_df["Score"] *= 100

        results_df = results_df.sort_values(
            by="Score",
            ascending=False
        )

        for _, row in results_df.iterrows():

            st.progress(
                float(row["Score"] / 100),
                text=f"{row['Class']} — {row['Score']:.1f}%"
            )

            if row['Class'] in results.risk_alerts:
                st.warning(RISK_MESSAGES[row['Class']])
