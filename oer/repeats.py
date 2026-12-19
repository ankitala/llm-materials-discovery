from .metrics import mean, paired_accuracy, regression
from .units import number

RUNS = ("archive", "rerun1", "rerun2", "rerun3")


def dispersion(values):
    x = list(map(number, values))
    avg = mean(x)
    if len(x) < 2:
        raise ValueError("Sample SD needs at least two observations")
    return {"mean": avg, "sd": (sum((v - avg) ** 2 for v in x) / (len(x) - 1)).sqrt()}


def score_column(observations, decisions, column, reference="target_mV"):
    if len({x["id"] for x in observations}) != len(observations):
        raise ValueError("Duplicate regression item")
    scores = regression((r[reference] for r in observations), (r[column] for r in observations))
    scores.update(paired_accuracy(({**r, "choice": r[column]} for r in decisions)))
    return scores


def summarize(observations, decisions, reference="target_mV"):
    runs = {c: score_column(observations, decisions, c, reference) for c in RUNS}
    stats = {
        field: dispersion(row[field] for row in runs.values())
        for field in ("mae", "rmse", "accuracy_pct")
    }
    items = [
        {
            "id": r["id"],
            **dispersion(r[k] for k in RUNS),
            "mean_abs_error_mV": mean(abs(number(r[k]) - number(r[reference])) for k in RUNS),
        }
        for r in observations
    ]
    votes = [
        dict(
            pair_id=r["pair_id"],
            order=r["order"],
            correct_runs=sum(r[k] == r["gold"] for k in RUNS),
        )
        for r in decisions
    ]
    return runs, stats, items, votes
