import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

from ..chemistry import key
from ..runtime import json_chat, read_rows, resolve, write_json


@dataclass(frozen=True)
class Settings:
    depth: int = 3
    window: int = 12
    advance: int = 3
    paths: int = 15
    mutations: int = 2
    workers: int = 15

    def __post_init__(self):
        if min(asdict(self).values()) < 1 or self.advance >= self.window or self.depth > 3:
            raise ValueError("Invalid search settings")


@dataclass(frozen=True)
class Proposal:
    material: dict
    sources: tuple[int, ...]
    depth: int
    score: float


def _batch(items, width):
    iterator = iter(items)
    while group := list(islice(iterator, width)):
        yield group


def _score(response):
    score = response["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("Invalid score")
    return float(score)


def _unique(proposals):
    best = {}
    for item in sorted(proposals, key=lambda p: -p.score):
        best.setdefault(key(item.material["formula"]), item)
    return list(best.values())


def _references(articles):
    seen = set()
    for paper in articles:
        for material in paper["material"]:
            identity = (
                (paper.get("doi") or paper.get("title") or "").strip().casefold(),
                material.get("formula") or material.get("material name"),
            )
            if all(identity) and identity not in seen:
                seen.add(identity)
                yield {k: paper.get(k) for k in ("title", "doi", "abstract")} | {
                    "material": material
                }


def design(articles, background, infer, evaluate, settings=Settings()):
    corpus = list(_references(articles))
    if not corpus:
        raise ValueError("Empty knowledge base")

    def screen(group):
        response = infer(
            "screen",
            background=background,
            references=[corpus[i] for i in group],
            limit=min(len(group), settings.advance),
        )
        indices = response["indices"]
        if (
            not isinstance(indices, list)
            or len(indices) > settings.advance
            or any(type(i) is not int or not 0 <= i < len(group) for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Invalid inspiration selection")
        return [group[i] for i in indices]

    def generate(job):
        prior, idx = job
        ids = (*prior.sources, idx) if prior else (idx,)
        references = [corpus[i] for i in ids]
        context = dict(background=background, references=references)
        if prior:
            context["parent"] = prior.material
            relevant = infer("relevance", **context)["relevant"]
            if type(relevant) is not bool:
                raise ValueError("Invalid relevance flag")
            if not relevant:
                return []
        draft = infer("recombine" if prior else "propose", **context)
        variants = [draft]
        for _ in range(settings.mutations):
            variants.append(infer("mutate", **context, candidate=draft, previous=tuple(variants)))
        options = []
        for candidate in variants:
            refined = infer("refine", **context, candidate=candidate)
            try:
                key(refined["formula"])
            except (KeyError, TypeError, ValueError):
                continue
            score = _score(
                evaluate("score", background=background, candidate=refined, references=references)
            )
            options.append(Proposal(refined, ids, len(ids), score))
        return options

    def cross_paths(parents, ids):
        available = [[i for i in ids if i not in p.sources] for p in parents]
        for offset in range(max(map(len, available), default=0)):
            for parent, choices in zip(parents, available, strict=True):
                if offset < len(choices):
                    yield parent, choices[offset]

    def compare(proposals):
        shortlist = _unique(proposals)[: settings.window]
        if len(shortlist) < 2:
            return shortlist
        response = evaluate(
            "rank",
            background=background,
            candidates=[
                dict(
                    material=item.material,
                    score=item.score,
                    references=[corpus[i] for i in item.sources],
                )
                for item in shortlist
            ],
        )
        order = response["order"]
        if (
            not isinstance(order, list)
            or any(type(i) is not int for i in order)
            or sorted(order) != list(range(len(shortlist)))
        ):
            raise ValueError("Invalid ranking")
        return [shortlist[i] for i in order]

    rounds = []
    parents = []
    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        inspirations = list(range(len(corpus)))
        while inspirations:
            groups = _batch(inspirations, settings.window)
            inspirations = [i for group in pool.map(screen, groups) for i in group]
            if len(inspirations) <= settings.paths or len(inspirations) <= settings.advance:
                break
        for depth in range(1, settings.depth + 1):
            if depth == 1:
                jobs = ((None, i) for i in inspirations)
            else:
                jobs = islice(cross_paths(parents, inspirations), settings.paths)
            candidates = [p for group in pool.map(generate, jobs) for p in group]
            if not candidates:
                break
            ranked = compare(candidates)
            rounds.append(ranked)
            parents = ranked[: settings.advance]
    if not rounds:
        raise ValueError("No valid candidates")
    finalists = compare([p for stage in rounds for p in stage[: settings.advance]])
    return {
        "rounds": [[asdict(p) for p in stage] for stage in rounds],
        "ranking": [asdict(p) for p in finalists],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("background")
    parser.add_argument("output")
    parser.add_argument("--render", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--judge-endpoint")
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    if Path(args.render).is_file():
        templates = json.loads(Path(args.render).read_text(encoding="utf8"))

        def render(stage, **payload):
            return [
                {"role": "system", "content": templates[stage]},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, allow_nan=False),
                },
            ]
    else:
        render = resolve(args.render)

    def backend(name, url):
        chat = json_chat(name, url)
        return lambda stage, **kwargs: chat(render(stage, **kwargs))

    infer = backend(args.model, args.endpoint)
    judge = backend(args.judge, args.judge_endpoint or args.endpoint)
    articles = read_rows(args.corpus)
    results = [
        design(articles, topic, infer, judge, Settings(workers=args.workers))
        for topic in read_rows(args.background)
    ]
    write_json(args.output, results)


if __name__ == "__main__":
    main()
