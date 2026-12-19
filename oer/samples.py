import json
from collections import defaultdict
from decimal import Decimal
from itertools import combinations
from random import Random

from .chemistry import key
from .records import validate
from .units import number

INSTRUCTION = 'You are an electrochemistry expert.\nGiven the catalyst\'s composition and structure information (base formula, structure type, support, and morphology),\nand a specific applied current density j (in mA·cm⁻²),\npredict the overpotential η (in mV) for the oxygen evolution reaction (OER) under those conditions.\nReturn the result in a structured JSON format: {"eta_mV": <number>}.'
ANCHORS = (10, 50, 100, 200, 300, 400, 500)
FIELDS = ("Material", "Structure_type", "Support", "Morphology", "Reaction", "j_mA_cm2")


def normalized_formula(formula, precision=2):
    if not isinstance(precision, int) or not 0 <= precision <= 20:
        raise ValueError("Use 0 to 20 decimal places")
    parts = []
    for e, w in key(formula):
        fraction = f"{Decimal(w.numerator) / Decimal(w.denominator):.{precision}f}"
        if Decimal(fraction) == 0:
            raise ValueError("Increase precision to preserve minor elements")
        parts.append(e + fraction)
    return "".join(parts)


def measurements(article, precision=2):
    for m in validate(article)["materials"]:
        for obs in m["overpotential"]:
            yield dict(
                Material=normalized_formula(m["formula"], precision),
                Structure_type=m["structure_type"],
                Support=m["support"],
                Morphology=m["morphology"],
                Reaction="OER",
                j_mA_cm2=obs["j_mA_cm2"],
                eta_mV=obs["eta_mV"],
            )


def inputs(row):
    if number(row["j_mA_cm2"]) <= 0 or row["Reaction"] != "OER":
        raise ValueError("Expected an OER measurement at positive current density")
    if any(not isinstance(row[k], str) or not row[k].strip() for k in FIELDS[:-1]):
        raise ValueError("Complete material fields are required")
    return {k: row[k] for k in FIELDS}


def sft(row):
    number(row["eta_mV"])
    return dict(
        instruction=INSTRUCTION,
        input=json.dumps(inputs(row), ensure_ascii=False),
        output=json.dumps({"eta_mV": row["eta_mV"]}),
    )


def preference_pairs(rows, *, mode="exact", seed=42, limit=None):
    if mode not in ("exact", "anchored") or (limit is not None and limit < 0):
        raise ValueError("Invalid mode or limit")
    rows = [r for r in rows if r.get("eta_mV") is not None]
    rng = Random(seed)
    buckets = defaultdict(list)
    free = []
    for i, row in enumerate(rows):
        inputs(row)
        number(row["eta_mV"])
        j = number(row["j_mA_cm2"])
        target = min(ANCHORS, key=lambda a: abs(a - j)) if mode == "anchored" else j
        if abs(j - target) <= 10:
            buckets[target].append(i)
        else:
            free.append(i)

    def valid(i, k):
        a, b = rows[i], rows[k]
        return a["Material"] != b["Material"] and number(a["eta_mV"]) != number(b["eta_mV"])

    pairs = {(i, k) for ids in buckets.values() for i, k in combinations(ids, 2) if valid(i, k)}
    for i in free:
        candidates = [
            (abs(number(r["j_mA_cm2"]) - number(rows[i]["j_mA_cm2"])), k)
            for k, r in enumerate(rows)
            if valid(i, k)
        ]
        if candidates:
            gap = min(candidates)[0]
            if gap <= 10:
                k = rng.choice([k for d, k in candidates if d == gap])
                pairs.add(tuple(sorted((i, k))))
    ordered = sorted(pairs)
    rng.shuffle(ordered)
    for i, k in ordered[:limit]:
        if rng.getrandbits(1):
            i, k = k, i
        a, b = rows[i], rows[k]
        better, worse = sorted([a, b], key=lambda x: number(x["eta_mV"]))
        payload = dict(A=inputs(a), B=inputs(b), A_material=a["Material"], B_material=b["Material"])
        if a["j_mA_cm2"] == b["j_mA_cm2"]:
            payload["j_mA_cm2"] = a["j_mA_cm2"]
        yield dict(
            instruction="Choose the OER catalyst with lower overpotential under the stated conditions. Return its Material string.",
            input=json.dumps(payload, ensure_ascii=False),
            chosen=better["Material"],
            rejected=worse["Material"],
        )
