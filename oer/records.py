from jsonschema import Draft202012Validator

from .chemistry import parse
from .literature import doi_key
from .units import number


def _record(**fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def _array(item, minimum=0):
    return {"type": "array", "items": item, "minItems": minimum}


def _article_schema():
    text = {"type": "string", "minLength": 1, "pattern": r"\S"}
    positive = {"type": "number", "exclusiveMinimum": 0}

    def observations(**fields):
        return _array(_record(**fields, conditions=text, source=text))

    material = _record(
        id=text,
        name=text,
        formula=text,
        structure_type=text,
        support=text,
        morphology=text,
        qualitative_activity=text,
        origins=_array(_record(feature=text, evidence=text, reasoning=text, source=text)),
        overpotential=observations(j_mA_cm2=positive, eta_mV={"type": "number"}),
        tafel=observations(mV_dec=positive),
        cdl=observations(mF_cm2=positive),
        stability=observations(observation=text),
    )
    material["anyOf"] = [
        {"properties": {name: {"minItems": 1}}} for name in ("overpotential", "tafel")
    ]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Curated OER article",
        **_record(doi=text, title=text, materials=_array(material, minimum=1)),
    }


SCHEMA = _article_schema()
VALIDATOR = Draft202012Validator(SCHEMA)


def validate(article):
    errors = sorted(VALIDATOR.iter_errors(article), key=lambda e: e.json_path)
    if errors:
        raise ValueError("\n".join(f"{e.json_path} {e.message}" for e in errors))
    doi_key(article["doi"])
    seen = set()
    for m in article["materials"]:
        parse(m["formula"])
        if m["id"] in seen:
            raise ValueError(f"Duplicate material ID {m['id']}")
        seen.add(m["id"])
        for name in ("overpotential", "tafel", "cdl"):
            for row in m[name]:
                for field, value in row.items():
                    if field not in ("source", "conditions"):
                        number(value)
    return article
