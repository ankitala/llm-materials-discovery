import argparse
import json
from pathlib import Path

from . import retrieval
from .literature import clean_markdown, deduplicate
from .records import validate
from .samples import measurements, preference_pairs, sft


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("clean", "validate", "deduplicate", "sft", "pairs", "retrieve"):
        p = commands.add_parser(name)
        p.add_argument("file", type=Path)
        if name == "sft":
            p.add_argument("--precision", type=int, default=2)
        if name == "pairs":
            p.add_argument("--mode", choices=["exact", "anchored"], default="exact")
            p.add_argument("--limit", type=int)
            p.add_argument("--seed", type=int, default=42)
        if name == "retrieve":
            p.add_argument("--model", required=True, type=Path)
            p.add_argument("--corpus", required=True, type=Path, nargs="+")
    a = parser.parse_args()
    if a.command == "clean":
        print(clean_markdown(a.file.read_text(encoding="utf8")))
        return
    obj = load(a.file)
    if a.command == "validate":
        emit({"doi": validate(obj)["doi"], "materials": len(obj["materials"])})
    elif a.command == "deduplicate":
        emit(list(deduplicate(obj)))
    elif a.command == "sft":
        emit([sft(r) for r in measurements(obj, a.precision)])
    elif a.command == "pairs":
        emit(list(preference_pairs(obj, mode=a.mode, limit=a.limit, seed=a.seed)))
    elif a.command == "retrieve":
        queries = obj["materials"]
        holdouts = set().union(*(retrieval.formula_keys(m["Material"]) for m in queries))
        entries, stats = retrieval.build_corpus(a.corpus, holdouts)
        neighbors = retrieval.retrieve(entries, queries, a.model)
        evidence = []
        for request in obj["requests"]:
            if not all(type(i) is int and 0 <= i < len(queries) for i in request):
                raise ValueError("Invalid query index")
            ids = retrieval.evidence_ids(*(neighbors[i] for i in request))
            evidence.append([entries[i] for i in ids])
        emit(dict(sources=stats, evidence=evidence))


if __name__ == "__main__":
    main()
