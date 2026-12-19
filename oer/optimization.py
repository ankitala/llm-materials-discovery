from collections import defaultdict
from statistics import fmean

from .metrics import mean
from .units import number


def select_starts(screening, count=10):
    records = [r for r in screening if number(r["j_mA_cm2"]) == 100]
    if count < 1 or len(records) < count:
        raise ValueError("Insufficient screening records")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate screening ID")
    return sorted(records, key=lambda r: number(r["eta_mV"]))[:count]


def summarize(rows, *, predicted, archived_float=False):
    groups = defaultdict(dict)
    for r in rows:
        value = number(r["round"])
        index = int(value)
        if index != value:
            raise ValueError("Round must be an integer")
        if index in groups[r["id"]]:
            raise ValueError("Duplicate trajectory step")
        groups[r["id"]][index] = number(r["eta_mV"])
    start = 0 if predicted else 1
    steps = range(start, 6)
    if not groups or any(set(t) != set(steps) for t in groups.values()):
        raise ValueError(f"Each trajectory needs exactly rounds {start} to 5")
    rounds = []
    for i in steps:
        xs = [t[i] for t in groups.values()]
        rounds.append(dict(round=i, mean=mean(xs), minimum=min(xs), maximum=max(xs)))
    decimal_drop = mean(t[start] - t[5] for t in groups.values())
    drop = (
        fmean(float(t[start]) - float(t[5]) for t in groups.values())
        if predicted and archived_float
        else decimal_drop
    )
    return dict(
        n=len(groups),
        rounds=rounds,
        final_mean=rounds[-1]["mean"],
        final_min=rounds[-1]["minimum"],
        mean_drop=drop,
        decimal_mean_drop=decimal_drop,
        mean_best=mean(min(t.values()) for t in groups.values()),
        improved=sum(t[start] > t[5] for t in groups.values()),
    )


def plot(rows, path, *, predicted, label=None):
    import matplotlib.pyplot as plt

    rows = list(rows)
    result = summarize(rows, predicted=predicted)
    steps = [r["round"] for r in result["rounds"]]
    series = defaultdict(dict)
    for r in rows:
        series[r["id"]][int(r["round"])] = float(r["eta_mV"])
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
        for s in series.values():
            ax.plot(
                steps, [s[i] for i in steps], color="#9dafbf", lw=1, alpha=min(0.6, 8 / len(series))
            )
        for field, legend, color in [
            ("mean", "Mean", "#135087"),
            ("minimum", "Round minimum", "#b34216"),
        ]:
            ax.plot(
                steps,
                [float(r[field]) for r in result["rounds"]],
                color=color,
                lw=2.2,
                marker="o",
                label=legend,
            )
        ax.set(xticks=steps, xlabel="Round", ylabel="Overpotential (mV)")
        ax.set_title(
            (label + "  ·  " if label else "")
            + ("Predicted" if predicted else "Measured")
            + " OER overpotential",
            fontsize=12,
            loc="left",
            weight="bold",
        )
        ax.legend(frameon=False, ncols=2)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def plot_summaries(rounds, path):
    import matplotlib.pyplot as plt

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
        x = [r["round"] for r in rounds]
        for field, label, color in [("mean", "Mean", "#135087"), ("minimum", "Minimum", "#b34216")]:
            y = [float(r[field]) for r in rounds]
            ax.plot(x, y, marker="o", label=label, color=color, lw=2)
            for step, v in zip(x, y, strict=True):
                ax.annotate(
                    f"{v:.1f}",
                    (step, v),
                    xytext=(0, 9 if field == "mean" else -16),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                )
        ax.set(xticks=x, xlabel="Experimental round", ylabel="Overpotential (mV)")
        ax.set_title("OER at 100 mA cm⁻²", loc="left", weight="bold")
        ax.margins(x=0.08, y=0.15)
        ax.legend(frameon=False, ncols=2)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(path, dpi=160)
        plt.close(fig)
