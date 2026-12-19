from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

from .units import number


def display(value, digits=1):
    return str(number(value).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def mean(values):
    values = list(map(number, values))
    if not values:
        raise ValueError("Empty input")
    return sum(values) / len(values)


def regression(targets, predictions):
    residuals = [number(p) - number(y) for y, p in zip(targets, predictions, strict=True)]
    return dict(
        n=len(residuals), mae=mean(map(abs, residuals)), rmse=mean(d * d for d in residuals).sqrt()
    )


def canonical(choice, order):
    if choice not in ("A", "B") or order not in ("A_first", "B_first"):
        raise ValueError("Invalid binary choice or display order")
    return choice if order == "A_first" else {"A": "B", "B": "A"}[choice]


def paired_accuracy(rows, *, frame="original"):
    if frame not in ("original", "display"):
        raise ValueError("Specify original or display labels")
    pairs = defaultdict(dict)
    gold = {}
    for row in rows:
        i, order = row["pair_id"], row["order"]
        if (
            order in pairs[i]
            or row["gold"] != gold.setdefault(i, row["gold"])
            or gold[i] not in ("A", "B")
        ):
            raise ValueError(f"Duplicate order or inconsistent gold for pair {i}")
        mapped = canonical(row["choice"], order)
        pairs[i][order] = mapped if frame == "display" else row["choice"]
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Both orders required for every pair")
    counts = [sum(row[o] == gold[i] for i, row in pairs.items()) for o in ("A_first", "B_first")]
    n = len(pairs)
    return dict(
        n_pairs=n,
        n_orders=2 * n,
        correct=sum(counts),
        accuracy_pct=Decimal(100 * sum(counts)) / (2 * n),
        a_first_pct=Decimal(100 * counts[0]) / n,
        b_first_pct=Decimal(100 * counts[1]) / n,
        consistency_pct=Decimal(100 * sum(p["A_first"] == p["B_first"] for p in pairs.values()))
        / n,
    )
