import re
from urllib.parse import unquote

ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
STOP = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)]?\s+)?(?:references(?: and notes)?|bibliography|acknowledg[e]?ments?|参考文献|致谢)[.:：]?$",
    re.I,
)


def doi_key(value):
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.I)
    key = unquote(value).casefold()
    if not re.fullmatch(r"10\.\d{4,9}/\S+", key):
        raise ValueError(f"Malformed DOI {value!r}")
    return key


def deduplicate(articles):
    seen = set()
    for article in articles:
        value = article.get("doi")
        if not value or not value.strip():
            yield article
            continue
        key = doi_key(value)
        if key not in seen:
            seen.add(key)
            yield {**article, "doi": key}


def sections(markdown):
    lines = markdown.lstrip("\ufeff").splitlines()
    level, title, body = 0, "", []
    fence = None
    for line in lines:
        mark = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if fence:
            if mark and mark[1].startswith(fence) and not line[mark.end() :].strip():
                fence = None
            body.append(line)
            continue
        if mark:
            fence = mark[1]
        heading = ATX.match(line)
        if heading:
            depth, name = len(heading[1]), heading[2]
        elif body and body[-1].strip() and re.fullmatch(r" {0,3}(?:=+|-+)\s*", line):
            depth, name = (1 if line.strip()[0] == "=" else 2), body.pop().strip()
        else:
            body.append(line.rstrip())
            continue
        if title or body:
            yield level, title, "\n".join(body).strip()
        level, title, body = depth, name, []
    if title or body:
        yield level, title, "\n".join(body).strip()


def clean_markdown(markdown):
    blocks = []
    skip = None
    for level, title, body in sections(markdown):
        if skip is not None and level > skip:
            continue
        skip = None
        if STOP.fullmatch(title.strip("*_ ")):
            skip = level
            continue
        block = (("#" * level + " " + title + "\n\n") if level else "") + body
        if block.strip():
            blocks.append(block.strip())
    return "\n\n".join(blocks)
