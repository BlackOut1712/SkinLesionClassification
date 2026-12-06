from base64 import b64encode
from html import escape
from io import BytesIO

from PIL import Image

from app.labels import CLASS_FULL_NAMES, DISCLAIMER, RISK_MESSAGES
from src.schemas.report_data import ReportData


def figure(image: Image.Image, caption: str) -> str:
    preview = image.convert("RGB")
    preview.thumbnail((760, 760))
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=88)
    data = b64encode(buffer.getvalue()).decode("ascii")
    caption = escape(caption)
    return (
        f'<figure><img src="data:image/jpeg;base64,{data}" alt="{caption}">'
        f'<figcaption>{caption}</figcaption></figure>'
    )


def render_html_report(report: ReportData) -> str:
    """
    Generuje raport w formacie HTML.
    """
    predicted_class = escape(CLASS_FULL_NAMES.get(report.predicted_class, report.predicted_class))
    score_rows = "".join(
        f"<tr><th scope='row'>{escape(CLASS_FULL_NAMES.get(code, code))} ({escape(code)})</th>"
        f"<td>{score:.1%}</td></tr>"
        for code, score in report.scores
    )
    alerts = "".join(f"<li>{escape(RISK_MESSAGES[code])}</li>" for code in report.risk_alert_classes)
    alerts_section = f"<h2>Model alerts</h2><ul>{alerts}</ul>" if alerts else ""
    image_label = "Analyzed crop" if report.is_cropped else "Original image"
    figures = figure(report.image, image_label)
    explanation = ""
    if report.gradcam is not None:
        gradcam = report.gradcam
        target_name = escape(CLASS_FULL_NAMES.get(gradcam.target_class, gradcam.target_class))
        explanation = (
            f"<p>Grad-CAM target class <strong>{target_name}</strong>"
            f" · {escape(gradcam.colormap)} · {gradcam.opacity:.0%} opacity</p>"
        )
        figures += figure(Image.fromarray(gradcam.heatmap), "Activation map")
        figures += figure(Image.fromarray(gradcam.overlay), "Grad-CAM overlay")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DermaHelp analysis report</title>
<style>
body {{ color:#222426; background:#f8f6f4; font: 1rem/1.5 system-ui,sans-serif; margin:0; }}
main {{ max-width: 62rem; margin: auto; padding: 2rem clamp(1rem, 5vw, 3rem); }}
h1,h2 {{ line-height:1.2; }}
.notice {{ background:#fff0e4; border-radius:.5rem; padding:.75rem 1rem; }}
table {{ border-collapse:collapse; width:100%; text-align:left; font-variant-numeric:tabular-nums; }}
th,td {{ border-bottom:1px solid #dcdcdc; padding:.4rem; }}
td {{ text-align:right; }}
.figures {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(13rem, 100%), 1fr)); gap:1rem; }}
figure {{ margin:0; text-align:center; }}
img {{ display:block; object-fit:contain; aspect-ratio:1; width:100%; border-radius:.5rem; background:#efeeed; }}
figcaption {{ margin-top:.5rem; }}
</style></head>
<body><main><h1>DermaHelp analysis report</h1><p class="notice">{DISCLAIMER}</p>
<h2>Classification results</h2><p>Predicted class <strong>{predicted_class}</strong></p>
<table><thead><tr><th scope="col">Class</th><th scope="col">Softmax score</th></tr></thead>
<tbody>{score_rows}</tbody></table>{alerts_section}
<h2>Image analysis</h2>{explanation}<div class="figures">{figures}</div></main></body></html>"""
