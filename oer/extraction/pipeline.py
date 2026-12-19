import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from ..literature import clean_markdown
from ..runtime import json_chat, read_rows, write_json
from .prompts import STAGES, SYSTEM


def _names(value):
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError("Invalid material list")
    return list(dict.fromkeys(v.strip() for v in value))


def _fields(obj, names):
    if not isinstance(obj, dict) or any(
        k not in obj or (obj[k] is not None and not isinstance(obj[k], str)) for k in names
    ):
        raise ValueError("Invalid extraction fields")
    return {k: obj[k] for k in names}


def _parse(obj, key):
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"Missing {key}")
    if key == "materials":
        return _names(obj[key])
    if key == "core":
        return {k: _names(obj[k]) for k in ("core", "related", "secondary")}
    value = obj[key]
    if key == "research summary":
        if value is None:
            return []
        return [_fields(value, ("research field", "scientific problem", "solutions", "results"))]
    if key in {"overpotential", "Tafel slope", "stability metrics", "activity detail"}:
        if not isinstance(value, list):
            raise ValueError(f"Expected an array for {key}")
        fields = (
            ("feature", "evidence", "reasoning", "source")
            if key == "activity detail"
            else ("source", "analysis", "testing_conditions", "metric")
        )
        return [_fields(v, fields) for v in value]
    return _fields(obj, [key])[key]


def extract(paper, complete, *, workers=1):
    meta = {key: paper.get(key) for key in ("title", "abstract", "doi")}
    body = clean_markdown(paper["markdown"])
    if not body or not (meta["abstract"] or meta["title"]):
        raise ValueError("Empty article")
    history = [{"role": "system", "content": SYSTEM}]

    def ask(context, index, **payload):
        key, template = STAGES[index]
        content = template
        if payload:
            content += "\n" + json.dumps(payload, ensure_ascii=False)
        message = {"role": "user", "content": content}
        obj = complete([*context, message])
        value = _parse(obj, key)
        context.extend(
            [message, {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}]
        )
        return value

    names = ask(history, 0, **meta)
    if not names:
        return {**meta, "material": []}
    roles = ask(history, 1, materials=names)
    assigned = [m for group in roles.values() for m in group]
    if sorted(assigned) != sorted(names):
        raise ValueError("Material classification must partition the candidate names")

    def one(name):
        thread = list(history)
        record = {"material name": name}
        for i, (key, _) in enumerate(STAGES[2:], 2):
            payload = {"material": name}
            if i == 2:
                payload["article"] = body
            if key == "activity detail":
                payload["activity"] = record["catalyst activity"]
            record[key] = ask(thread, i, **payload)
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        materials = list(pool.map(one, roles["core"]))
    return {**meta, "material": materials}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("articles")
    parser.add_argument("output")
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    complete = json_chat(args.model, args.endpoint)
    rows = [extract(r, complete, workers=args.workers) for r in read_rows(args.articles)]
    write_json(args.output, rows)


if __name__ == "__main__":
    main()
