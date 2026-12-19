from collections import defaultdict


def render(result, findings):
    p = result["protocol"]
    coverage = result["ranking_coverage"]
    literature = result["literature_coverage"]
    lines = [
        "| Mode | Labels | Fig. 5b | Starts | Seed score | Pairs | Unequal currents | DOIs | Descriptor DOIs | Study articles |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| {p['mode']} | {p['labels']} | {p['distance']} | {p['design_starts']} | {p['seed_score']} "
        f"| {coverage['used']}/{coverage['available']} | {coverage['unequal_current']} "
        f"| {literature['article_dois']} | {literature['descriptor_dois']} | {literature['study_articles']} |",
    ]
    sections = defaultdict(list)
    for row in findings:
        sections[row["section"]].append(row)
    for section, rows in sections.items():
        lines.extend(
            [
                "",
                f"## {section}",
                "",
                "| Metric | Reported | Calculated | Unit | Status | Scope |",
                "| --- | ---: | ---: | --- | --- | --- |",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['key']}` | {r['reported']} | {r['calculated'] or '—'} | {r['unit']} | {r['status']} | {r['scope']} |"
            )
    return "\n".join(lines) + "\n"
