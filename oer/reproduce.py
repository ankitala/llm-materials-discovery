import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import descriptors, optimization, repeats
from .metrics import display, paired_accuracy, regression
from .neighbors import nearest
from .protocol import Protocol, coverage_summary, select_pairs
from .retrieval import REFERENCES_PER_MATERIAL
from .units import number

MODELS = ("ibm", "quokka", "naturelm", "llamat")
GROUPS = {
    "initial_100": 100,
    "opt_100_first_edit": 100,
    "closed_loop_start": 10,
    "closed_loop_round5_10": 10,
}


def read(path):
    with path.open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(data):
    hashes = json.loads((data / "checksums.json").read_text())
    expected_files = {
        "regression.csv",
        "ranking.csv",
        "evidence.csv",
        "simulated.csv",
        "closed_loop.csv",
        "fig5.csv",
        "queries.csv",
        "literature.csv",
        "identities.csv",
        "screening.csv",
        "coverage.csv",
    }
    optional = {"closed_loop_early.csv", "paper.csv"}
    check(
        expected_files <= hashes.keys() <= expected_files | optional, "Unexpected checksum manifest"
    )
    for name, expected in hashes.items():
        actual = hashlib.sha256((data / name).read_bytes()).hexdigest()
        check(expected == actual, f"Checksum mismatch for {name}")


def evidence(rows, *, allow_partial=False):
    seen = {}
    reg = set()
    k = REFERENCES_PER_MATERIAL
    incomplete = set()
    for row in rows:
        ids = list(map(int, row["evidence_ids"].split()))
        check(ids == sorted(set(ids)) and all(0 <= i < 1919 for i in ids), "Invalid evidence IDs")
        key = row["id"]
        if row["task"] == "mae":
            check(len(ids) == k and key not in reg, "Regression evidence mismatch")
            reg.add(key)
        elif row["task"] == "rank":
            check(
                2 <= len(ids) <= 2 * k and row["order"] in ("A_first", "B_first"),
                "Ranking evidence mismatch",
            )
            if len(ids) < k:
                check(allow_partial, "Insufficient ranking evidence")
                incomplete.add(key)
            orders = seen.setdefault(key, {})
            check(row["order"] not in orders, "Duplicate evidence row")
            orders[row["order"]] = ids
        else:
            raise ValueError("Unknown task")
    check(
        reg == set(map(str, range(90))) and set(seen) == set(map(str, range(1000))),
        "Missing evidence",
    )
    check(
        all(len(v) == 2 and v["A_first"] == v["B_first"] for v in seen.values()),
        "Order-dependent evidence",
    )
    return dict(
        regression_items=len(reg),
        order_invariant_pairs=len(seen),
        insufficient_pairs=len(incomplete),
    )


def predictions(data, out, plots, protocol):
    reg = read(data / "regression.csv")
    captured = read(data / "ranking.csv")
    check(len(reg) == 90 and len(captured) == 2000, "Expected 90 measurements and 2000 decisions")
    ranking, inventory = select_pairs(captured, protocol)
    write(
        out / "ranking_selection.csv",
        [
            dict(
                pair_id=r["pair_id"],
                j_A=r["j_A_mA_cm2"],
                j_B=r["j_B_mA_cm2"],
                selected=protocol.legacy or number(r["j_A_mA_cm2"]) == number(r["j_B_mA_cm2"]),
            )
            for r in captured
            if r["order"] == "A_first"
        ],
    )
    scores, stats, items, votes = repeats.summarize(reg, ranking, protocol.target("reruns"))
    write(out / "rerun_predictions.csv", items)
    write(out / "rerun_votes.csv", votes)
    for k in ("rag", *MODELS):
        scores[k] = repeats.score_column(reg, ranking, k, protocol.target(k))
    for k in ("sft", "s1_mat_pred"):
        scores[k] = regression((r[protocol.target(k)] for r in reg), (r[k] for r in reg))
        if k in captured[0]:
            scores[k].update(paired_accuracy({**row, "choice": row[k]} for row in ranking))
    for k, value in scores.items():
        value["target_column"] = protocol.target(k)
    sensitivity = []
    for k in scores:
        for ref in ("target_mV", "target_v2_mV"):
            metrics = regression((r[ref] for r in reg), (r[k] for r in reg))
            sensitivity.append(
                dict(model=k, target=ref, selected=protocol.target(k) == ref, **metrics)
            )
    write(out / "label_sensitivity.csv", sensitivity)
    simulated = read(data / "simulated.csv")
    screening = read(data / "screening.csv")
    check(
        len(screening) == 100 and all(number(r["j_mA_cm2"]) == 100 for r in screening),
        "Expected 100 screened catalysts measured at 100 mA cm^-2",
    )
    selected = optimization.select_starts(screening, count=protocol.design_starts)
    write(out / "selected_starts.csv", selected)
    start = {r["id"]: r["initial_prediction_mV"] for r in selected}
    all_ids = {r["id"] for r in screening}
    names = {
        "ibm": "IBM SAC-LLM-FT-Multitask",
        "quokka": "Quokka-13B-Instruct",
        "llamat": "LLaMat-3-Chat",
        "naturelm": "NatureLM-8x7B-Inst",
        "s1_mat_opt": "S1-Mat-Opt",
    }
    present = {r["model"] for r in simulated}
    check(set(MODELS) <= present <= names.keys(), "Unexpected model coverage")
    trajectories = {}
    for model in names:
        if model not in present:
            continue
        rows = [t for t in simulated if t["model"] == model]
        check({r["id"] for r in rows} <= all_ids, "Unknown experimental seed")
        subset = [r for r in rows if r["id"] in start]
        check({r["id"] for r in subset} == start.keys(), "Missing selected seed")
        if not protocol.legacy:
            subset = [
                {**r, "eta_mV": start[r["id"]]} if number(r["round"]) == 0 else r for r in subset
            ]
        trajectories[model] = optimization.summarize(
            subset, predicted=True, archived_float=protocol.legacy
        )
        if plots:
            optimization.plot(subset, out / f"{model}.png", predicted=True, label=names[model])
    return dict(
        scores=scores,
        repeat_statistics=stats,
        simulated=trajectories,
        ranking_coverage=inventory,
        evidence=evidence(read(data / "evidence.csv"), allow_partial=True),
    )


def experiment(data, out, plots):
    full = read(data / "closed_loop.csv")
    check(len(full) == 50, "Expected 10 complete experimental trajectories")
    detail = optimization.summarize(full, predicted=False)
    rounds = [dict(source="complete", **r) for r in detail["rounds"]]
    final = [r for r in full if number(r["round"]) == 5]
    best = min(final, key=lambda r: number(r["eta_mV"]))["id"]
    trajectory = sorted((r for r in full if r["id"] == best), key=lambda r: number(r["round"]))
    write(out / "best_trajectory.csv", trajectory)
    write(out / "rounds.csv", rounds)
    if plots:
        optimization.plot(full, out / "closed_loop_complete.png", predicted=False)
        optimization.plot_summaries(rounds, out / "closed_loop.png")
    return dict(experimental_rounds=rounds, complete_workbook=detail, best_trajectory=trajectory)


def matrix(rows):
    return np.array([[float(r[f]) for f in descriptors.FEATURES] for r in rows])


def endpoints(groups, space, control, best_id, out):
    starts = groups["closed_loop_start"]
    ends = {r["id"]: r for r in groups["closed_loop_round5_10"]}
    ids = [r["id"] for r in starts]
    check(
        len(ends) == len(ids) and set(ids) == ends.keys() and best_id in ends,
        "Inconsistent closed-loop identifiers",
    )
    initial = space.centroid_distances(control, matrix(starts))
    final = matrix([ends[i] for i in ids])
    distance = space.centroid_distances(control, final)
    outside = space.outside(control, final)
    rows = []
    for i, (pc1, pc2) in enumerate(space.project(final)):
        rows.append(
            dict(
                id=ids[i],
                pc1=pc1,
                pc2=pc2,
                best=ids[i] == best_id,
                initial_distance=initial[i],
                final_distance=distance[i],
                outside=bool(outside[i]),
            )
        )
    write(out / "closed_loop_endpoints.csv", rows)
    return dict(
        outside=int(outside.sum()),
        farther=int((distance > initial).sum()),
        best=rows[ids.index(best_id)],
    )


def composition(data, out, protocol, best_id):
    fit = read(data / "fig5.csv")
    check(
        Counter(r["group"] for r in fit) == {"control": 100, "generated": 100},
        "Invalid Fig. 5 inputs",
    )
    control, generated = [
        matrix([r for r in fit if r["group"] == g]) for g in ("control", "generated")
    ]
    figure = descriptors.compare(control, generated, method=protocol.distance)
    distances = figure.pop("distances")
    indexed = []
    for g in ("control", "generated"):
        rows = [r for r in fit if r["group"] == g]
        for r, distance in zip(rows, distances[g], strict=True):
            a, b = figure["distance"]["thresholds"]
            indexed.append(
                dict(
                    group=g,
                    id=r["id"],
                    method=protocol.distance,
                    distance=distance,
                    above_r95=distance > a,
                    above_r99=distance > b,
                )
            )
    write(out / "fig5_distances.csv", indexed)
    space = descriptors.Space(matrix(fit))
    write(
        out / "projection.csv",
        [
            dict(group=r["group"], id=r["id"], pc1=a, pc2=b)
            for r, (a, b) in zip(fit, space.project(matrix(fit)), strict=True)
        ],
    )
    queries = read(data / "queries.csv")
    check(Counter(r["group"] for r in queries) == GROUPS, "Invalid query groups")
    groups = {g: [r for r in queries if r["group"] == g] for g in GROUPS}
    figure["closed_loop"] = endpoints(groups, space, control, best_id, out)
    init = space.transform(matrix(groups["initial_100"]))
    lit = read(data / "literature.csv")
    coverage = coverage_summary(read(data / "coverage.csv"), len(lit))
    reference = space.transform(matrix(lit))
    identities = read(data / "identities.csv")
    full = {r["identity_id"] for r in identities if r["kind"] == "full"}
    ratio = {r["identity_id"] for r in identities if r["kind"] == "metal"}
    check({r["ratio_id"] for r in lit} == ratio, "Missing metal reference")
    totals = {}
    detail = []
    for g, rows in groups.items():
        x = space.transform(matrix(rows))
        ids, d = nearest(x, reference)
        in_ids, initial_d = nearest(x, init, leave_one_out=g == "initial_100")
        totals[g] = dict(
            n=len(rows),
            literature_distance=float(np.median(d)),
            initial_distance=float(np.median(initial_d)),
            formula_hits=sum(r["formula_id"] in full for r in rows),
            ratio_hits=sum(r["ratio_id"] in ratio for r in rows),
        )
        for i, r in enumerate(rows):
            detail.append(
                dict(
                    group=g,
                    id=r["id"],
                    literature_ratio_id=lit[ids[i]]["ratio_id"],
                    literature_distance=d[i],
                    initial_id=groups["initial_100"][in_ids[i]]["id"],
                    initial_distance=initial_d[i],
                    formula_match=r["formula_id"] in full,
                    ratio_match=r["ratio_id"] in ratio,
                )
            )
    write(out / "neighbors.csv", detail)
    return dict(fig5=figure, neighbors=totals, literature_coverage=coverage)


def compare_reference(result, references):
    findings = []
    for spec in references:
        value = result
        for part in spec["key"].split("."):
            if isinstance(value, list):
                value = value[int(part)]
            else:
                value = value.get(part)
            if value is None:
                break
        expected = spec["reported"]
        shown = display(value, len(expected.partition(".")[2])) if value is not None else ""
        status = (
            "unavailable" if value is None else ("match" if shown == expected else "difference")
        )
        scope = ""
        if (
            value is not None
            and "accuracy_pct" in spec["key"].split(".")
            and "ranking_coverage" in result
        ):
            coverage = result["ranking_coverage"]
            if coverage["used"] != coverage["required"]:
                scope = f"{coverage['used']} of {coverage['required']} pairs"
                status = "partial"
            elif coverage["unequal_current"]:
                scope = f"archive includes {coverage['unequal_current']} unequal-current pairs"
        if spec["key"] == "scores.rag.accuracy_pct":
            short = result.get("evidence", {}).get("insufficient_pairs", 0)
            if short and value is not None:
                status = "partial"
                scope = ", ".join(
                    filter(None, (scope, f"{short} pairs with insufficient evidence"))
                )
        if (
            spec.get("section") == "Table S14"
            and not result["literature_coverage"]["count_matches_study"]
        ):
            info = result["literature_coverage"]
            scope = f"{info['article_dois']} distinct DOIs vs {info['study_articles']} reported articles"
            if status == "match":
                status = "partial"
        if spec["key"].startswith("experimental_rounds."):
            scope = result["experimental_rounds"][int(spec["key"].split(".")[1])]["source"]
        findings.append({**spec, "calculated": shown, "status": status, "scope": scope})
    return findings


def run(data, out, plots=True, *, protocol=None):
    if protocol is None:
        protocol = Protocol()
    verify(data)
    out.mkdir(parents=True, exist_ok=True)
    experimental = experiment(data, out, plots)
    result = {
        "protocol": protocol.metadata(),
        **predictions(data, out, plots, protocol),
        **experimental,
        **composition(data, out, protocol, experimental["best_trajectory"][-1]["id"]),
    }
    (out / "results.json").write_text(
        json.dumps(result, indent=2, default=str, allow_nan=False) + "\n"
    )
    findings = compare_reference(result, read(Path(__file__).with_name("references.csv")))
    write(out / "comparison.csv", findings)
    write(out / "table11.csv", [r for r in findings if r["section"] == "Table S11"])
    from .report import render

    (out / "summary.md").write_text(render(result, findings), encoding="utf8")
    return result, findings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--protocol", choices=["manuscript", "archive"], default="manuscript")
    parser.add_argument(
        "--labels",
        choices=["original", "v2"],
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not (args.data / "checksums.json").is_file():
        parser.error(
            "The numerical bundle is required for replay. Set --data to the directory containing checksums.json."
        )
    if args.protocol == "archive" and args.labels:
        parser.error("--labels applies only to the manuscript protocol")
    protocol = Protocol(args.protocol, args.labels)
    suffix = args.protocol + ("-original" if args.labels == "original" else "")
    out = args.out or Path("results") / suffix
    print(protocol.metadata())
    _, rows = run(args.data, out, not args.no_plots, protocol=protocol)
    for r in rows:
        print(
            f"{r['status']:12} {r['section']:15} {r['key']:55} {r['calculated'] or '—':>7}  reported {r['reported']}"
        )
    print(dict(Counter(r["status"] for r in rows)))
    print(out / "summary.md")


if __name__ == "__main__":
    main()
