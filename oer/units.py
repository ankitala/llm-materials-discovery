import math
import re
import unicodedata
from decimal import Decimal


def number(value):
    if (
        not isinstance(value, (int, float, Decimal, str))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ValueError("Expected a finite number")
    return Decimal(str(value))


def convert(value, unit, quantity):
    u = unicodedata.normalize("NFKC", unit).replace("−", "-").replace("μ", "u")
    u = re.sub(r"[\s·⋅^{}()]", "", u)
    factors = {
        "eta": {"mV": "1", "V": "1000", "uV": "0.001"},
        "j": {"mA": "1", "A": "1000", "uA": "0.001"},
        "tafel": {"mV": "1", "V": "1000", "uV": "0.001"},
        "cdl": {"mF": "1", "F": "1000", "uF": "0.001"},
    }
    if quantity not in factors:
        raise ValueError(f"Unknown quantity {quantity}")
    scale = Decimal(1)
    if quantity in ("j", "cdl"):
        match = re.fullmatch(r"([um]?[AF])(/cm2|cm-2|/m2|m-2)", u)
        if not match:
            raise ValueError("Explicit area normalization is required")
        u, area = match.groups()
        if "c" not in area:
            scale = Decimal("0.0001")
    elif quantity == "tafel":
        match = re.fullmatch(r"([um]?V)(?:/dec(?:ade)?|dec(?:ade)?-1)", u)
        if not match:
            raise ValueError("Expected a slope per decade")
        u = match[1]
    if u not in factors[quantity]:
        raise ValueError(f"Unsupported {quantity} unit {unit!r}")
    return float(number(value) * scale * Decimal(factors[quantity][u]))
