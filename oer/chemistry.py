import re
import unicodedata
from collections import defaultdict
from fractions import Fraction

SYMBOLS = frozenset(
    (
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
        "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm "
        "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr "
        "Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og "
    ).split()
)
METALS = SYMBOLS - set("H He C N O F Ne P S Cl Ar Se Br Kr I Xe At Rn Ts Og".split())

NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
TERM = re.compile(rf"([A-Z][a-z]?|\))({NUMBER})?")
PHASE = re.compile(r"^(?:[αβγδεκ]|alpha|beta|gamma|delta|hexagonal)-", re.I)
SUPPORT = re.compile(
    r"(?:/|@|supportedon)(?:NF|Ni-?foam|nickel-?foam|CC|carbon-?cloth|CP|carbon-?paper|"
    r"GC|glassy-?carbon|FTO|ITO|GCE|CFP|SS|stainless-?steel|rGO|graphene|"
    r"C|NC|N-C|NG|CNTs?|N-?CNTs?|NCNTs?)$",
    re.I,
)
PHASE_LABEL = re.compile(r"-?(?:LDHs?|MOFs?|oxyhydroxide|alloy)$", re.I)
VARIABLE_ANION = re.compile(rf"(?:O|S|N|F){NUMBER}?[+\-]?(?:[xyzδΔ−])$", re.I)
MORPHOLOGY = re.compile(
    r"\s+(?:NDs?|NSs?|NPs?|NWs?|NTs?|nanodots?|nanocages?|nanoparticles?|nanosheets?|nanowires?|nanotubes?|nanofibers?)\s*$",
    re.I,
)


def clean_formula(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = MORPHOLOGY.sub("", text)
    text = text.translate(str.maketrans({"−": "-", "–": "-", "—": "-", "⋅": "·", "∙": "·"}))
    text = re.sub(
        r"\\(?:mathrm|mathsf|textrm|mathbf|mathit|text|operatorname|ce|left|right|rm)\b", "", text
    )
    text = re.sub(r"\\cdot|\\bullet", "·", text)
    text = text.replace(r"\delta", "δ")
    text = re.sub(r"\\(?:,|;|!|\s)", "", text)
    text = re.sub(r"\s+|[\$\{\}_]", "", text)
    return PHASE.sub("", text).replace("[", "(").replace("]", ")")


def stoichiometry(text, symbols=SYMBOLS):
    if not text:
        return None
    total = defaultdict(Fraction)
    for idx, part in enumerate(text.split("·")):
        prefix = re.match(NUMBER, part) if idx else None
        multiplier = Fraction(prefix[0]) if prefix else Fraction(1)
        cursor = prefix.end() if prefix else 0
        stacks = [defaultdict(Fraction)]
        while cursor < len(part):
            if part[cursor] == "(":
                stacks.append(defaultdict(Fraction))
                cursor += 1
                continue
            match = TERM.match(part, cursor)
            if not match:
                return None
            token, amount = match.groups()
            value = Fraction(amount) if amount else Fraction(1)
            if value <= 0:
                return None
            if token == ")":
                if len(stacks) == 1 or not stacks[-1]:
                    return None
                group = stacks.pop()
                for element, coefficient in group.items():
                    stacks[-1][element] += value * coefficient
            elif token in symbols:
                stacks[-1][token] += value
            else:
                return None
            cursor = match.end()
        if len(stacks) != 1 or not stacks[-1] or multiplier <= 0:
            return None
        for element, coefficient in stacks[0].items():
            total[element] += multiplier * coefficient
    return {element: value for element, value in total.items() if value > 0} or None


def rational_key(amounts):
    if not amounts or min(amounts.values()) <= 0:
        raise ValueError("Expected positive stoichiometry")
    total = sum(amounts.values())
    return tuple(sorted((e, v / total) for e, v in amounts.items()))


def nominal_ooh(metals):
    return rational_key(dict(rational_key(metals)) | {"O": Fraction(2), "H": Fraction(1)})


def literature_composition(active, symbols, metals):
    full = stoichiometry(active, symbols)
    if full:
        metal = {k: v for k, v in full.items() if k in metals}
        return full, metal, "explicit_formula"
    stripped = PHASE_LABEL.sub("", active)
    if stripped == active:
        stripped = VARIABLE_ANION.sub("", active)
    if stripped != active:
        ratio = stoichiometry(stripped, symbols)
        if ratio and ratio.keys() <= metals and (len(ratio) == 1 or re.search(r"\d", stripped)):
            return None, ratio, "explicit_metal_ratio"
    return None, {}, "ambiguous_formula"


def literature_candidates(raw, symbols=SYMBOLS, metals=METALS):
    cleaned = clean_formula(raw)
    active = SUPPORT.sub("", cleaned)
    full, metal, mode = literature_composition(active, symbols, metals)
    if full or metal:
        if mode == "explicit_formula" and active != cleaned:
            mode = "explicit_supported_phase"
        return [(full, metal, mode, active)]
    components = re.split(r"[/@]|(?<=[0-9)])-(?=[A-Z])", active)
    candidates = []
    for component in components if len(components) > 1 else ():
        component = PHASE.sub("", component)
        if not re.search(r"\d", component):
            continue
        _, ratio, _ = literature_composition(component, symbols, metals)
        if ratio:
            candidates.append((None, ratio, "explicit_composite_phase_ratio", component))
    return candidates


def parse(formula):
    if not isinstance(formula, str) or re.search(r"[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]", formula):
        raise ValueError(f"Expected an uncharged formula: {formula!r}")
    stack = []
    for char in formula:
        if char in "([":
            stack.append(char)
        elif char in ")]" and (not stack or stack.pop() != {")": "(", "]": "["}[char]):
            raise ValueError(f"Mismatched brackets in {formula!r}")
    if stack:
        raise ValueError(f"Unmatched bracket in {formula!r}")
    amounts = stoichiometry(clean_formula(formula))
    if not amounts:
        raise ValueError(f"Cannot parse {formula!r}")
    return amounts


def key(formula, *, metals_only=False):
    amounts = parse(formula)
    if metals_only:
        amounts = {e: v for e, v in amounts.items() if e in METALS}
    return rational_key(amounts)


def composition_vector(formula, basis, *, metals_only=False):
    fractions = dict(key(formula, metals_only=metals_only))
    if len(basis) != len(set(basis)) or fractions.keys() - set(basis) or set(basis) - SYMBOLS:
        raise ValueError("Provide a unique element basis covering the whole formula")
    return [float(fractions.get(e, 0)) for e in basis]
