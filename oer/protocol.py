from dataclasses import dataclass

from .units import number


@dataclass(frozen=True)
class Protocol:
    name: str = "manuscript"
    labels: str | None = None

    def __post_init__(self):
        if self.name not in ("manuscript", "archive"):
            raise ValueError("Expected manuscript or archive")
        if self.labels not in (None, "original", "v2") or (self.legacy and self.labels is not None):
            raise ValueError("A common label set applies only to manuscript mode")

    @property
    def legacy(self):
        return self.name == "archive"

    @property
    def distance(self):
        return "knn5" if self.legacy else "centroid"

    @property
    def design_starts(self):
        return 100 if self.legacy else 10

    def target(self, model):
        if self.legacy:
            return "target_v2_mV" if model == "s1_mat_pred" else "target_mV"
        return "target_mV" if self.labels == "original" else "target_v2_mV"

    def metadata(self):
        return {
            "mode": self.name,
            "seed_score": "normalized formula" if self.legacy else "original formula",
            "labels": "model-specific" if self.legacy else self.labels or "v2",
            "distance": self.distance,
            "design_starts": self.design_starts,
            "ranking": "archived pairs" if self.legacy else "same current only",
        }


def select_pairs(rows, protocol):
    by_id = {}
    for row in rows:
        i = row["pair_id"]
        actual = tuple(number(row[f"j_{side}_mA_cm2"]) for side in ("A", "B"))
        if min(actual) <= 0:
            raise ValueError("Nonpositive current density")
        meta, orders = by_id.setdefault(i, ((actual, row["gold"]), set()))
        order = row["order"]
        if meta != (actual, row["gold"]) or order in orders:
            raise ValueError(f"Inconsistent ranking records for {i}")
        orders.add(order)
    if not by_id or any(orders != {"A_first", "B_first"} for _, orders in by_id.values()):
        raise ValueError("Ranking requires both orders")
    unequal = {i for i, ((currents, _), _) in by_id.items() if currents[0] != currents[1]}
    selected = [r for r in rows if protocol.legacy or r["pair_id"] not in unequal]
    if not selected:
        raise ValueError("No eligible pairs")
    return selected, dict(
        available=len(by_id), unequal_current=len(unequal), used=len(selected) // 2, required=1000
    )


def coverage_summary(rows, reference_count):
    if len(rows) != 1:
        raise ValueError("Expected one literature coverage row")
    info = {k: int(v) for k, v in rows[0].items()}
    if info["metal_ratios"] != reference_count or not (
        0 < info["descriptor_dois"] <= info["article_dois"]
        and 0 < info["full_formula_dois"] <= info["article_dois"]
        and info["study_articles"] > 0
    ):
        raise ValueError("Inconsistent literature coverage")
    info["count_matches_study"] = info["article_dois"] == info["study_articles"]
    return info
