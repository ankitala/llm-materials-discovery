import re
from fractions import Fraction

from ..chemistry import stoichiometry

METALS = frozenset(
    (
        "Ni Fe Co Ce Pr Sm La Nd Eu Gd Tb Dy Ho Er Tm Yb Lu "
        "Sc Ti V Cr Mn Cu Zn Y Zr Nb Mo Hf Ta W Mg Al Ca Ga Ge Sr In Sn Bi"
    ).split()
)
ACTION = re.compile(
    r"(ADD|INC|DEC|DEL)\s*,\s*([a-z]{1,2})(?:\s*,\s*(\d+(?:\.\d+)?|\.\d+))?", re.I | re.ASCII
)


def parse_action(text):
    if not isinstance(text, str):
        return None
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(lines) == 2:
        if not re.fullmatch(r"analysis:\s*\S.*", lines[0], re.I) or not lines[1].lower().startswith(
            "action:"
        ):
            return None
    elif len(lines) != 1:
        return None
    if len(re.findall(r"\b(?:ADD|INC|DEC|DEL)\s*,", text, re.I)) != 1:
        return None
    match = ACTION.fullmatch(re.sub(r"^action:\s*", "", lines[-1], flags=re.I))
    if not match:
        return None
    op, symbol, raw = match.groups()
    op, symbol = op.upper(), symbol.capitalize()
    if symbol not in METALS or (op == "DEL") != (raw is None):
        return None
    if raw is None:
        return op, symbol, None
    if len(raw) > 24:
        return None
    delta = Fraction(raw)
    return (op, symbol, delta) if 0 < delta <= Fraction(3, 10) else None


def composition(formula):
    if not isinstance(formula, str):
        raise ValueError("Invalid composition")
    text = formula.strip().removesuffix("OOH")
    if not re.fullmatch(r"(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?|\.\d+)?)+", text):
        raise ValueError("Invalid composition")
    amounts = stoichiometry(text, symbols=METALS)
    if not amounts:
        raise ValueError("Invalid metal fractions")
    total = sum(amounts.values())
    return {k: v / total for k, v in amounts.items()}


def canonical(values):
    if not values or min(values.values()) <= 0:
        raise ValueError("Invalid metal fractions")
    total = sum(values.values())
    target = {e: 100 * w / total for e, w in values.items()}
    counts = {e: max(1, round(w)) for e, w in target.items()}
    if len(counts) > 100:
        raise ValueError("Unrepresentable fraction")
    while sum(counts.values()) != 100:
        direction = 1 if sum(counts.values()) < 100 else -1
        choices = [e for e, v in counts.items() if v + direction > 0]
        chosen = min(choices, key=lambda e: (direction * (counts[e] - target[e]), -target[e], e))
        counts[chosen] += direction
    return "".join(
        f"{e}{counts[e] / 100:.2f}" for e in sorted(counts, key=lambda e: (-counts[e], e))
    )


def apply_action(formula, text):
    action = parse_action(text)
    if not action:
        return False, formula
    op, element, delta = action
    try:
        values = composition(formula)
        original = canonical(values)
        if (op == "ADD" and element in values) or (op != "ADD" and element not in values):
            return False, formula
        if op == "DEL":
            del values[element]
        elif op == "DEC":
            if delta >= values[element]:
                return False, formula
            values[element] -= delta
        else:
            values[element] = values.get(element, 0) + delta
        changed = canonical(values)
        if changed == original:
            return False, formula
        if op in {"INC", "DEC"}:
            diff = composition(changed)[element] - composition(original)[element]
            if (op == "INC" and diff <= 0) or (op == "DEC" and diff >= 0):
                return False, formula
        return True, changed
    except ValueError:
        return False, formula
