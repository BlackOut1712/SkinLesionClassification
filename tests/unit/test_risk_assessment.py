from src.risk_assessment import assess_risk


def test_alerts_include_only_configured_classes_above_threshold():
    scores = {"mel": 0.25, "bcc": 0.2, "akiec": 0.05, "nv": 0.5}

    assert assess_risk(scores) == {"mel": 0.25}
    assert assess_risk(scores, threshold=0.25) == {}
