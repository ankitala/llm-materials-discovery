import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ("Material", "Structure_type", "Support", "Morphology", "j_mA_cm2")
REFERENCES_PER_MATERIAL = 3
FORMULA = re.compile(r"(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?){2,}")
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?")
OER = re.compile(r"\bOER\b|oxygen evolution", re.I)
OTHER = re.compile(r"\b(?:HER|ORR)\b|hydrogen evolution|oxygen reduction", re.I)
MV = re.compile(r"\d\s*mV\b", re.I)
CURRENT = re.compile(r"(\d+(?:\.\d+)?)\s*mA\s*(?:[/·⋅]\s*)?cm\s*[-−–^(){}\s]*2\b", re.I)


def plain(value, limit=0):
    text = " ".join(str(value or "").split())
    return text[:limit] if limit else text


def formula_keys(text):
    keys = set()
    for formula in FORMULA.findall(unicodedata.normalize("NFKC", plain(text))):
        if not any(char.isdigit() for char in formula):
            continue
        composition = defaultdict(float)
        for element, count in ELEMENT.findall(formula):
            if element not in ("O", "H"):
                composition[element] += float(count or 1)
        if len(composition) >= 2 and (total := sum(composition.values())) > 0:
            keys.add(
                tuple(
                    sorted(
                        (element, round(count / total, 4)) for element, count in composition.items()
                    )
                )
            )
    return keys


def query_key(material):
    return tuple(plain(material.get(field)) for field in FIELDS)


def build_corpus(paths, holdouts):
    entries = []
    seen = set()
    summary = {}
    for path in map(Path, paths):
        filename = path.name
        if filename in summary:
            raise ValueError("Source filenames must be unique")
        content = path.read_bytes()
        articles = json.loads(content)
        summary[filename] = {
            "articles": len(articles),
            "sha256": hashlib.sha256(content).hexdigest(),
            "kept": 0,
            "excluded_formula_matches": 0,
            "duplicates": 0,
        }
        stats = summary[filename]
        for article_idx, article in enumerate(articles):
            if not isinstance(article, dict) or not isinstance(article.get("material"), list):
                continue
            title = plain(article.get("title"), 175)
            abstract = article.get("abstract")
            doi = plain(article.get("doi"))
            materials = [item for item in article["material"] if isinstance(item, dict)]
            related = [title, abstract]
            for material in materials:
                related.extend(
                    (
                        material.get("material name"),
                        material.get("formula"),
                        material.get("overpotential"),
                    )
                )
            if any(formula_keys(value) & holdouts for value in related):
                stats["excluded_formula_matches"] += 1
                continue
            for material_idx, material in enumerate(materials):
                formula = plain(material.get("formula") or material.get("material name"), 100)
                morphology = plain(material.get("morphology summary"), 145)
                measurements = material.get("overpotential")
                if not isinstance(measurements, list):
                    continue
                for measurement_idx, measurement in enumerate(measurements):
                    if not isinstance(measurement, dict):
                        continue
                    value = plain(measurement.get("metric"))
                    conditions = plain(measurement.get("testing_conditions"))
                    analysis = plain(measurement.get("analysis"))
                    context = " ".join((value, conditions, analysis))
                    if not (
                        formula
                        and MV.search(value)
                        and (
                            OER.search(context) or (OER.search(title) and not OTHER.search(context))
                        )
                    ):
                        continue
                    key = (doi.casefold() or title.casefold(), formula.casefold(), value.casefold())
                    if key in seen:
                        stats["duplicates"] += 1
                        continue
                    seen.add(key)
                    currents = sorted(
                        {
                            float(number)
                            for number in CURRENT.findall(
                                unicodedata.normalize("NFKC", f"{value} {conditions}")
                            )
                        }
                    )
                    evidence = f"{formula}; reported OER overpotential: {value[:165]}"
                    if conditions and conditions.lower() not in {
                        "none",
                        "do not include",
                        "not reported",
                    }:
                        evidence += f"; conditions: {conditions[:145]}"
                    if doi:
                        evidence += f"; DOI: {doi}"
                    entries.append(
                        {
                            "source": filename,
                            "article": article_idx,
                            "material": material_idx,
                            "measurement": measurement_idx,
                            "formula": formula,
                            "title": title,
                            "doi": doi,
                            "current_densities": currents,
                            "evidence": evidence,
                            "retrieval_text": f"OER electrocatalyst {formula}. {title}. {morphology}. "
                            f"Current densities (mA cm^-2): {', '.join(map(str, currents))}.",
                        }
                    )
                    stats["kept"] += 1
    if len(entries) < REFERENCES_PER_MATERIAL:
        raise ValueError("Fewer than three eligible literature measurements")
    return entries, summary


def query_text(material):
    f, s, support, morph, j = query_key(material)
    return (
        f"OER electrocatalyst {f}. Structure: {s}. Support: {support}. Morphology: {morph}. "
        f"Current density (mA cm^-2): {j}."
    )


def encode_batches(batches, model_path, *, batch_size=128, device="cpu"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if batch_size < 1:
        raise ValueError("Provide texts and a positive batch size")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True).float().eval().to(device)

    def encode(texts):
        if not texts:
            raise ValueError("Empty batch")
        chunks = []
        for offset in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[offset : offset + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            hidden = encoder(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            chunks.append(torch.nn.functional.normalize(pooled, dim=1))
        return torch.cat(chunks)

    with torch.inference_mode():
        return [encode(texts) for texts in batches]


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite embedding matrix")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero embedding")
    return x / norms


def topk(
    queries,
    documents,
    currents,
    document_currents,
    k=REFERENCES_PER_MATERIAL,
    bonus=0.05,
    batch_size=128,
):
    q, d = _unit(queries), _unit(documents)
    if (
        len(q) != len(currents)
        or len(d) != len(document_currents)
        or not 0 < k <= len(d)
        or batch_size < 1
    ):
        raise ValueError("Mismatched metadata, k or batch size")
    hits = defaultdict(list)
    for i, items in enumerate(document_currents):
        for j in set(map(float, items)):
            hits[j].append(i)
    result = []
    for start in range(0, len(q), batch_size):
        scores = q[start : start + batch_size] @ d.T
        for r, vec in enumerate(scores):
            current = currents[start + r]
            if current is not None:
                vec[hits[float(current)]] += bonus
            result.append(np.argsort(-vec, kind="stable")[:k].tolist())
    return result


def evidence_ids(*neighbors):
    if len(neighbors) not in (1, 2):
        raise ValueError("One regression query or two ranking queries required")
    k = REFERENCES_PER_MATERIAL
    if any(len(set(r[:k])) != k for r in neighbors):
        raise ValueError("Insufficient neighbours")
    return sorted({i for row in neighbors for i in row[:k]})


def retrieve(entries, materials, model_path, *, device="cpu"):
    import torch

    if len(entries) < REFERENCES_PER_MATERIAL:
        raise ValueError("At least three reference measurements required")
    docs, queries = encode_batches(
        [[e["retrieval_text"] for e in entries], [query_text(m) for m in materials]],
        model_path,
        device=device,
    )
    current_groups = defaultdict(list)
    for i, material in enumerate(materials):
        j = query_key(material)[-1]
        if j:
            current_groups[float(j)].append(i)
    with torch.inference_mode():
        scores = queries @ docs.T
        for j, indices in current_groups.items():
            bonus = torch.tensor(
                [0.05 if j in e["current_densities"] else 0.0 for e in entries], device=device
            )
            scores[indices] = scores[indices] + bonus
        return scores.topk(REFERENCES_PER_MATERIAL, dim=1).indices.cpu().tolist()
