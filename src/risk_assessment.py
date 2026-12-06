from src.config import HIGH_RISK_CLASSES, RISK_THRESHOLD


def assess_risk(
    probabilities: dict[str, float],
    threshold: float = RISK_THRESHOLD
) -> dict[str, float]:
    """
    Zwraca listę klas niebezpiecznych, których prawdopodobieństwo przekroczyło threshold.
    """

    return {
        class_name: probabilities[class_name]
        for class_name in HIGH_RISK_CLASSES
        if probabilities[class_name] > threshold
    }