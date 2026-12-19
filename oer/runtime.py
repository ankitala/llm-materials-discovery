import importlib
import json
from pathlib import Path


def resolve(spec):
    module, name = spec.split(":", 1)
    callback = getattr(importlib.import_module(module), name)
    if not callable(callback):
        raise TypeError(spec)
    return callback


def read_rows(path):
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected nonempty records")
    return rows


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


def json_chat(model, endpoint=None):
    from openai import OpenAI

    client = OpenAI(base_url=endpoint, timeout=120, max_retries=3)

    def complete(messages):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ValueError("Truncated response")
        obj = json.loads(choice.message.content)
        if not isinstance(obj, dict):
            raise ValueError("Expected an object")
        return obj

    return complete
