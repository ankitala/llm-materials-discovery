import json
import math

from ..chemistry import key
from ..runtime import read_rows
from ..samples import FIELDS, INSTRUCTION


def unpack(row, task):
    if "input" in row:
        payload = row["input"]
        if isinstance(payload, str):
            payload = json.loads(payload)
    elif task == "eta":
        payload = {k: row[k] for k in FIELDS if k in row}
    else:
        payload = {k: row[k] for k in ("A", "B", "j_mA_cm2") if k in row}
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Missing material description")
    if task == "rank":
        a, b = payload["A"], payload["B"]
        if not isinstance(a, dict) or not isinstance(b, dict) or a["Material"] == b["Material"]:
            raise ValueError("Invalid material pair")
        currents = [m["j_mA_cm2"] for m in (a, b, payload) if "j_mA_cm2" in m]
        if "j_mA_cm2" not in payload and not all("j_mA_cm2" in m for m in (a, b)):
            raise ValueError("Missing current density")
        if len(set(map(float, currents))) != 1:
            raise ValueError("Different current densities")
        current = float(currents[0])
        allowed = {"A", "B", "A_material", "B_material", "j_mA_cm2"}
        payload = {k: v for k, v in payload.items() if k in allowed}
        for side in ("A", "B"):
            payload[side] = {k: v for k, v in payload[side].items() if k in FIELDS}
            if (
                side + "_material" in payload
                and payload[side + "_material"] != payload[side]["Material"]
            ):
                raise ValueError("Inconsistent material name")
    else:
        current = float(payload["j_mA_cm2"])
        if not payload.get("Material"):
            raise ValueError("Missing material")
        payload = {k: v for k, v in payload.items() if k in FIELDS}
    if current <= 0 or not math.isfinite(current):
        raise ValueError("Invalid current density")
    return payload


def prompt(row, task):
    default = INSTRUCTION if task == "eta" else "Compare the OER performance of the two catalysts."
    text = json.dumps(unpack(row, task), ensure_ascii=False, allow_nan=False)
    return row.get("instruction", default).strip() + "\n\nInput:\n" + text + "\n\nOutput:"


def label(row, task):
    if "label" in row:
        value = row["label"]
    elif task == "eta":
        value = row.get("output", row.get("true_eta_mV", row.get("eta_mV")))
        if isinstance(value, str):
            value = json.loads(value)
        if isinstance(value, dict):
            value = value["eta_mV"]
    elif "chosen" in row:
        pair = unpack(row, task)
        names = [pair[side]["Material"] for side in ("A", "B")]
        value = names.index(row["chosen"])
        if "rejected" in row and row["rejected"] != names[1 - value]:
            raise ValueError("Inconsistent preference")
    else:
        value = {"A": 0, "B": 1}[row["gold"]]
    if isinstance(value, bool) or value is None:
        raise ValueError("Missing numeric target")
    value = float(value)
    if not math.isfinite(value) or (task == "rank" and value not in (0, 1)):
        raise ValueError("Invalid target")
    return value


def material_ids(row, task):
    payload = unpack(row, task)
    materials = [payload] if task == "eta" else [payload["A"], payload["B"]]
    ids = set()
    for material in materials:
        name = material["Material"].strip()
        if not name:
            raise ValueError("Missing material")
        try:
            ids.add(key(name))
        except ValueError:
            ids.add(name)
    if len(ids) != len(materials):
        raise ValueError("Pair contains the same material twice")
    return ids


def dataset(path, task, holdout=None):
    rows = read_rows(path)
    if holdout is not None:
        test = set()
        for row in read_rows(holdout):
            test.update(material_ids(row, task))
        if any(test & material_ids(row, task) for row in rows):
            raise ValueError("Training and test materials overlap")
    return [(prompt(row, task), label(row, task)) for row in rows]
