"""Small numerical helpers for normalized, uncalibrated emotion scores."""


def round_distribution(scores: dict) -> dict:
    """Allocate 100 percentage points by largest remainder.

    Rounding each bin then subtracting the error from the winner can make a
    runner-up overtake it. This method preserves rank and sums to exactly 100
    integer points before converting back to floats.
    """
    total = sum(scores.values())
    if total <= 0:
        raise ValueError("A distribution needs positive total mass")
    exact = {label: value * 100 / total for label, value in scores.items()}
    points = {label: int(value) for label, value in exact.items()}
    remaining = 100 - sum(points.values())
    order = sorted(exact, key=lambda label: exact[label] - points[label], reverse=True)
    for label in order[:remaining]:
        points[label] += 1
    return {label: value / 100 for label, value in points.items()}
