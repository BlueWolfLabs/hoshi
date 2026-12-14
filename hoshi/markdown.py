# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Regions of one page (already read and cleaned) -> Markdown in the model's reading order.

Rules, in short:
* the model's region order is the reading order;
* captions and notes are attached to their figure / table / code block (nearest in reading order); table and figure
  captions are written first, then the body, then the notes; notes found before their body move to the closest
  earlier body; captions and notes that are not next to their body in reading order stay ordinary text;
* text regions lying inside a list region (>= 80 % of their area) become the list's items;
* page numbers, side notes, page footnotes, stamps and unknown regions are not written;
* headings become '# ', formulas '$$...$$', tables HTML, code fenced, figures an image link.
"""
from __future__ import annotations

import math
import re
import string
from dataclasses import dataclass, field

TEXT_LIKE = frozenset({"text", "title", "image_caption", "image_footnote", "table_caption", "table_footnote",
                       "code_caption", "ref_text", "phonetic", "header", "footer", "page_number", "aside_text",
                       "page_footnote"})
WRITTEN_AS_TEXT = frozenset({"text", "equation", "phonetic", "ref_text", "footer", "header"})
CJK = frozenset({"zh", "ja", "ko"})
_HALF = {c: c - 0xFEE0 for r in ((0xFF21, 0xFF3A), (0xFF41, 0xFF5A), (0xFF10, 0xFF19)) for c in range(r[0], r[1] + 1)}


@dataclass
class Item:
    kind: str                       # region label (image/table/code bodies keep their own label)
    box: tuple                      # pixel corners on the page (x, y, x, y, ...)
    order: int                      # reading order
    text: str | None = None
    lang: str | None = None         # code blocks: language tag
    code_kind: str | None = None    # code blocks: 'code' or 'algorithm'
    image_ref: str = ""             # figures: link target
    members: list = field(default_factory=list)
    span: str = "text"             # what the region holds: text / equation / image / table / seal / char


# ----------------------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------------------
def _extent(b):
    if len(b) == 4:
        return tuple(b)
    xs, ys = b[0::2], b[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def _inside(a, b) -> bool:
    ax0, ay0, ax1, ay1 = _extent(a)
    bx0, by0, bx1, by1 = _extent(b)
    return ax0 >= bx0 and ay0 >= by0 and ax1 <= bx1 and ay1 <= by1


def _centre_gap(a, b) -> float:
    ca = (sum(a[0::2]) / (len(a) // 2), sum(a[1::2]) / (len(a) // 2))
    cb = (sum(b[0::2]) / (len(b) // 2), sum(b[1::2]) / (len(b) // 2))
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1])


def _share_inside(a, b) -> float:
    """part of a's area (first four numbers taken as a rectangle) that lies in b"""
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if ix1 < ix0 or iy1 < iy0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1])
    return 0 if area == 0 else (ix1 - ix0) * (iy1 - iy0) / area


# ----------------------------------------------------------------------------------------------------------------------
# text of one region
# ----------------------------------------------------------------------------------------------------------------------
def detect_lang(text: str) -> str:
    if not text:
        return ""
    from fast_langdetect import detect_language
    t = "".join(c for c in text.replace("\n", "") if not 0xD800 <= ord(c) <= 0xDFFF)[:128]
    try:
        code = detect_language(t)
    except Exception:  # noqa: BLE001
        import unicodedata
        code = detect_language("".join(c for c in t if unicodedata.category(c)[0] != "C"))
    try:
        return code.lower()
    except Exception:  # noqa: BLE001
        return ""


def _para(it: Item) -> str:
    """the text of a region as it goes into the Markdown. Latin text keeps one trailing space (the page writer strips
    it again unless something is appended); Chinese/Japanese/Korean text and words broken with a hyphen do not."""
    c = it.text
    if c is None or it.span not in ("text", "equation"):
        return ""
    if it.span == "equation":
        return c.strip()
    c = c.translate(_HALF)
    lang = detect_lang(c)
    c = c.strip()
    if not c:
        return ""
    if lang in CJK or (len(c) >= 2 and c[-1] == "-" and c[-2] in string.ascii_letters):
        return c
    return c + " "


# ----------------------------------------------------------------------------------------------------------------------
# figures, tables and code with their captions and notes
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Group:
    family: str                     # image / table / code
    body: Item
    captions: list
    notes: list


def _not_nested(items: list[Item]) -> list[Item]:
    """items not lying inside another item of the same list (two identical boxes drop each other)"""
    return [a for a in items if not any(a is not b and _inside(a.box, b.box) for b in items)]


def _attach(bodies: list[Item], extras: list[Item]) -> list[list[Item]]:
    """each extra -> the body nearest in reading order (equal distance: nearest centre)"""
    out = [[] for _ in bodies]
    for e in extras:
        if not bodies:
            continue
        gaps = [abs(e.order - b.order) for b in bodies]
        near = [k for k, g in enumerate(gaps) if g == min(gaps)]
        k = near[0]
        if len(near) > 1:
            d = math.inf
            for j in near:
                cd = _centre_gap(e.box, bodies[j].box)
                if cd < d:
                    d, k = cd, j
        out[k].append(e)
    return out


def _run(xs: list[Item], step: int, body: int) -> list[Item]:
    """the unbroken run of xs (sorted by distance to the body) starting with the first one"""
    kept = xs[:1]
    for prev, cur in zip(xs, xs[1:]):
        if cur.order == prev.order + step or set(range(min(prev.order, cur.order) + 1, max(prev.order, cur.order))) == {body}:
            kept.append(cur)
        else:
            break
    return kept


def _group(family: str, items: list[Item]) -> tuple[list[Group], list[Item]]:
    """-> groups, and the family's items that stay ordinary text"""
    bodies = _not_nested([i for i in items if i.kind == family])
    caps = _attach(bodies, _not_nested([i for i in items if i.kind == f"{family}_caption"]))
    notes = _attach(bodies, _not_nested([i for i in items if i.kind == f"{family}_footnote"]))
    groups = [Group(family, b, caps[k], notes[k]) for k, b in enumerate(bodies)]
    if family != "code":
        moved = []
        for k, g in enumerate(groups):
            moved += [(n, k) for n in g.notes if n.order < g.body.order]
            g.notes = [n for n in g.notes if n.order >= g.body.order]
        for n, k0 in moved:                           # a note above its body goes to the closest body before it
            best, dist = None, math.inf
            for k, g in enumerate(groups):
                if k != k0 and g.body.order <= n.order and n.order - g.body.order < dist:
                    best, dist = k, n.order - g.body.order
            if best is not None:
                groups[best].notes.append(n)
        for g in groups:
            if g.captions:
                g.captions = _run(sorted(g.captions, key=lambda x: -x.order), -1, g.body.order)
            if g.notes:
                notes_sorted = sorted(g.notes, key=lambda x: x.order)
                kept = notes_sorted[:1]
                for prev, cur in zip(notes_sorted, notes_sorted[1:]):
                    if cur.order != prev.order + 1:
                        break
                    kept.append(cur)
                g.notes = kept
    for g in groups:
        g.captions.sort(key=lambda x: x.order)
        g.notes.sort(key=lambda x: x.order)
    used = {id(g.body) for g in groups} | {id(x) for g in groups for x in g.captions + g.notes}
    return groups, [i for i in items if id(i) not in used]


def _code_lang(code: str | None) -> tuple[str, str]:
    """strip a ``` fence; a leading <_lang_> tag names the language (else 'txt')"""
    if not code:
        return "txt", ""
    lines = code.splitlines()
    a, b = (1 if lines and lines[0].startswith("```") else 0), len(lines)
    if lines and b > a and lines[b - 1].strip() == "```":
        b -= 1
    code = "\n".join(lines[a:b]).strip() if a < b else ""
    if code.startswith("<_"):
        end = code.find("_>")
        if end != -1:
            return code[2:end].lower(), code[end + 2:]
    return "txt", code


# ----------------------------------------------------------------------------------------------------------------------
_SPAN = {"image": "image", "table": "table", "equation": "equation", "seal": "seal", "char": "char"}
_FAMILY = {"image": ("image", "image_caption", "image_footnote"), "table": ("table", "table_caption", "table_footnote"),
           "code": ("code", "code_caption")}
_SINGLE = ("title", "text", "ref_text", "phonetic", "header", "footer", "page_number", "aside_text", "page_footnote",
           "equation", "seal", "char")


def page_markdown(regions: list, width: int, height: int, image_ref=None, with_empty_share: bool = False):
    """regions: cleaned protocol.Region list in reading order; width/height: page size the boxes refer to;
    image_ref(x0, y0, x1, y1) -> link target of a figure ('' = no link).
    with_empty_share: also return the share of page blocks without any text (1.0 for a page without blocks)."""
    items: list[Item] = []
    for k, r in enumerate(regions):
        box = tuple(int(v * (width if j % 2 == 0 else height)) for j, v in enumerate(r.box))
        it = Item(r.label, box, k, r.text, span=_SPAN.get(r.label, "text"))
        if r.label == "title" and it.text:
            it.text = re.sub(r"\n\s*", " ", it.text).strip()
        elif r.label in ("code", "algorithm"):
            it.lang, it.text = _code_lang(it.text)
            it.code_kind, it.kind = r.label, "code"
        elif r.label == "image":
            x0, y0, x1, y1 = _extent(box)
            it.image_ref = image_ref(x0, y0, x1, y1) if (image_ref and x0 < x1 and y0 < y1) else ""
        items.append(it)

    entries: list = []
    lists = [i for i in items if i.kind == "list"]
    in_list = set()
    for t in [i for i in items if i.kind == "text"] + [i for i in items if i.kind == "ref_text"]:
        for lst in lists:
            if _share_inside(t.box, lst.box) >= 0.8:
                lst.members.append(t)
                in_list.add(id(t))
                break
    entries += [x for x in lists if x.members]
    entries += [i for i in items if i.kind in _SINGLE and id(i) not in in_list]
    for fam, kinds in _FAMILY.items():
        groups, loose = _group(fam, [i for i in items if i.kind in kinds])
        entries += groups
        for i in loose:
            i.kind = "text"
        entries += loose
    entries.sort(key=lambda x: x.body.order if isinstance(x, Group) else x.order)

    md = "\n\n".join(s.strip() for s in map(_render, entries) if s.strip())
    if not with_empty_share:
        return md
    if not entries:
        return md, 1.0
    blank = sum(1 for x in entries if not isinstance(x, Group) and x.kind != "list"
                and not ((x.text or "") if x.span != "image" else "").strip())
    return md, blank / len(entries)


def _render(x) -> str:
    if isinstance(x, Group):
        caps = "".join(_para(c) + "  \n" for c in x.captions)
        if x.family == "table":
            return caps + ("\n" + x.body.text + "\n" if x.body.text else "") + "".join("\n" + _para(n) + "  " for n in x.notes)
        if x.family == "image":
            link = f"![](images/{x.body.image_ref})" if x.body.image_ref else ""
            if x.notes:
                return caps + link + "".join("  \n" + _para(n) for n in x.notes)
            return link + "".join("  \n" + _para(c) for c in x.captions)
        if x.body.code_kind == "code":
            return caps + f"```{x.body.lang}\n{_para(x.body)}\n```"
        return caps + _para(x.body)
    if x.kind == "list":
        return "".join(_para(m) + "  \n" for m in x.members)
    if x.kind == "title":
        return "# " + _para(x)
    if x.kind in WRITTEN_AS_TEXT:
        return _para(x)
    if x.kind == "char":
        return "" if (x.text is None or len(x.text) <= 5) else "\n" + x.text + "\n"
    return ""
