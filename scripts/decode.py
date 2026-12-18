"""Turn the word model's per-frame outputs into text, and score text against labels."""

from collections.abc import Sequence

BLANK = 0


def greedy_collapse(best: Sequence[int], blank: int = BLANK) -> list[int]:
    """Merge repeated symbols, then remove blanks: C C _ _ A A _ T T -> C A T."""
    out: list[int] = []
    previous: int | None = None
    for symbol in best:
        if symbol != previous and symbol != blank:
            out.append(symbol)
        previous = symbol
    return out


def edit_distance(a: Sequence[int] | str, b: Sequence[int] | str) -> int:
    """Fewest insertions, deletions and substitutions that turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]


def character_error_rate(
    predictions: Sequence[Sequence[int] | str], references: Sequence[Sequence[int] | str]
) -> float:
    """Total edit distance over total reference length, across all clips."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in number")
    characters = sum(len(r) for r in references)
    if characters == 0:
        raise ValueError("references are empty")
    errors = sum(edit_distance(p, r) for p, r in zip(predictions, references))
    return errors / characters
