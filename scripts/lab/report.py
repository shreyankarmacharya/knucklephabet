"""Numbers as the experiment reports print them."""

from collections.abc import Sequence


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def count_pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}% ({part}/{whole})" if whole else "-"


def spread(values: Sequence[float]) -> float:
    return float(max(values) - min(values))
