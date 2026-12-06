from src.schemas.analysis_result import AnalysisResult
from src.schemas.report_data import GradCamReportData, ReportData


def prepare_report_data(
    result: AnalysisResult, gradcam: GradCamReportData | None
) -> ReportData:
    """
    Zbiera dane potrzebne do raportu i formatuje je do obiektu ReportData
    """
    scores = sorted(result.probabilities.items(), key=lambda item: item[1], reverse=True)
    return ReportData(
        predicted_class=result.predicted_class,
        scores=tuple(scores),
        risk_alert_classes=tuple(result.risk_alerts),
        image=result.image,
        is_cropped=result.roi is not None,
        gradcam=gradcam,
    )
