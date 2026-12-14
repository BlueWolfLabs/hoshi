# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""The Hoshi reading chain for one page image.

1. plain reading;
2. if the page is turned or skewed: straighten it and read again; the straightened reading is kept when it is at least
   as long as the plain one;
3. very long, small-print pages are cut into overlapping strips, each strip is read, and the parts are joined;
4. a page where the layout finds (almost) nothing is read again in two halves, the longer result is kept.
All thresholds are fixed; nothing depends on file names or on knowing where a page comes from.
"""
from __future__ import annotations

import difflib
import io
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import pages as PG
from .reader import Reader

# ---- fixed thresholds -------------------------------------------------------------------------------------------
TILE_RATIO = 2.0          # strips only for pages longer than 2:1
SMALL_PX = 4.0            # ... or whose characters end up smaller than this after the model's 1036 px resize
TARGET_PX = 7.0           # strip height chosen so that characters reach about this size
STEP = 1.4                # strip length in units of the short side
OVERLAP = 0.12            # strip overlap in units of the short side
STRAIGHTEN_MIN_SKEW = 0.5   # degrees
KEEP_STRIPS = (7.078, 9981.5)   # strips are kept only if est. char height < 7.078 px AND long side > 9981.5 px
EMPTY_CHARS, EMPTY_SHARE = 30, 0.3


# ---- geometry (strips) -------------------------------------------------------------------------------------------
def char_height_after_resize(path: Path) -> float:
    import cv2
    from .orient.quality import ANALYSIS_PX, analyse_image
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    ch = analyse_image(im).char_h * max(h, w) / ANALYSIS_PX
    return ch * 1036 / h


def cut_positions(path: Path, small: bool = False, ratio: bool = True):
    """None if no strips are needed; else (vertical, [(a, b), ...] strip spans incl. overlap, (w, h))"""
    im = Image.open(path)
    w, h = im.size
    vertical = h >= w
    long_, short = (h, w) if vertical else (w, h)
    step = None
    if ratio and long_ / short > TILE_RATIO:
        step = int(STEP * short)
    elif small:
        chp = char_height_after_resize(path)
        if 0 < chp < SMALL_PX:
            vertical, long_, short = True, h, w
            step = int(h * chp / TARGET_PX)
            if step >= 0.8 * h:
                return None
    if step is None:
        return None
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    ink = (gray < 200).sum(axis=1 if vertical else 0)
    cuts, pos = [0], 0
    while long_ - pos > step * (1 + 0.2 / STEP):          # cut at the emptiest row near each target
        lo, hi = max(pos + int(0.8 * step), 0), min(pos + step + int(0.2 * step), long_ - 1)
        window = ink[lo:hi]
        cut = lo + int(np.argmin(window)) if len(window) else pos + step
        cuts.append(cut)
        pos = cut
    cuts.append(long_)
    ov = int(OVERLAP * short)
    spans = [(max(0, a - (ov if k else 0)), min(long_, b + (ov if k < len(cuts) - 2 else 0)))
             for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))]
    return vertical, spans, (w, h)


def _strips(path: Path, c) -> list[bytes]:
    vertical, spans, (w, h) = c
    im = Image.open(path).convert("RGB")
    out = []
    for a, b in spans:
        buf = io.BytesIO()
        im.crop((0, a, w, b) if vertical else (a, 0, b, h)).save(buf, format="PNG")
        out.append(buf.getvalue())
    return out


def _blocks(md: str):
    return [b for b in re.split(r"\n\s*\n", md.strip()) if b.strip()]


def _norm(t: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"<[^>]+>", " ", t)).lower()


def _rows(tbl: str):
    return re.findall(r"<tr[^>]*>.*?</tr>", tbl, flags=re.S | re.I)


def _ncols(row: str) -> int:
    return sum(int(m or 1) for m in re.findall(r"<t[dh][^>]*?(?:colspan=\"?(\d+)\"?)?[^>]*>", row, flags=re.I))


def join_strips(parts: list[str]) -> str:
    """join strip readings: drop blocks repeated in the overlap, merge a table cut in two"""
    out = _blocks(parts[0]) if parts else []
    for part in parts[1:]:
        nxt = _blocks(part)
        tail = [_norm(b) for b in out[-6:]]
        while nxt:
            n0 = _norm(nxt[0])
            if not n0:
                nxt.pop(0)
                continue
            if not any(n0 == t or (len(n0) > 8 and (n0 in t or difflib.SequenceMatcher(None, n0, t).ratio() > 0.9)) for t in tail):
                break
            nxt.pop(0)
        if out and nxt and "<table" in out[-1].lower() and nxt[0].lower().lstrip().startswith("<table"):
            r1, r2 = _rows(out[-1]), _rows(nxt[0])
            if r1 and r2 and _ncols(r1[0]) == _ncols(r2[0]):
                seen = {_norm(x) for x in r1}
                out[-1] = re.sub(r"</table>\s*$", "", out[-1].rstrip(), flags=re.I) + "".join(x for x in r2 if _norm(x) not in seen) + "</table>"
                nxt.pop(0)
        out += nxt
    return "\n\n".join(out)


def straighten(path: Path):
    """None if the page is upright and straight; else (rotation, skew, straightened PIL image)"""
    import cv2
    from .orient.quality import analyse, normalise
    im = cv2.imread(str(path))
    q = analyse(im)
    if q.blank or (q.rotation == 0 and abs(q.skew_deg) <= STRAIGHTEN_MIN_SKEW):
        return None
    fixed = normalise(im, q)
    return q.rotation, q.skew_deg, Image.fromarray(cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB))


def _line_count(md: str) -> int:
    return sum(1 for ln in md.splitlines() if ln.strip()) + md.count("<tr")


# ---- the chain ---------------------------------------------------------------------------------------------------
class Chain:
    def __init__(self, reader: Reader):
        self.reader = reader

    async def _read(self, path: Path) -> tuple[str, float]:
        page = PG.load(str(path))[0]
        res = await self.reader.read(page)
        return res.markdown, res.empty_share

    async def _read_strips(self, src: Path, c, tmp: Path) -> str:
        parts = []
        for k, b in enumerate(_strips(src, c)):
            f = tmp / f"strip{k:02d}.png"
            f.write_bytes(b)
            parts.append((await self._read(f))[0])
            f.unlink()
        return join_strips(parts)

    @staticmethod
    def _empty(md: str, share: float) -> bool:
        return len(_norm(md)) < EMPTY_CHARS or share > EMPTY_SHARE

    async def _read_full(self, src: Path, plain: tuple[str, float] | None, straightened: bool, tmp: Path) -> str:
        """straighten + strips (also for small print) + retry in halves"""
        c = cut_positions(src, small=True, ratio=True)
        if plain is not None and not c and not straightened and not self._empty(*plain):
            return plain[0]
        if c:
            return await self._read_strips(src, c, tmp)
        first = await self._read(src)
        if not self._empty(*first):
            return first[0]
        w, h = Image.open(src).size
        ov = int(0.06 * h)
        second = await self._read_strips(src, (True, [(0, h // 2 + ov), (h // 2 - ov, h)], (w, h)), tmp)
        return first[0] if len(_norm(second)) <= len(_norm(first[0])) else second

    async def read(self, image: bytes) -> dict:
        """one page image (PNG/JPEG bytes) -> {"markdown", "choice"}"""
        with tempfile.TemporaryDirectory(prefix="hoshi_") as d:
            tmp = Path(d)
            img = tmp / "page.img"
            img.write_bytes(image)
            plain = await self._read(img)
            st = straighten(img)
            up_md = None
            if st:
                up = tmp / "upright.png"
                st[2].save(up)
                try:
                    up_md = (await self._read(up))[0]
                except Exception:  # noqa: BLE001 - the straightened reading failed: stay with the plain one
                    st = None
            take_up = st is not None and len(up_md) >= len(plain[0])
            c = cut_positions(img, small=False, ratio=True)
            take_strips = False
            if c:
                w, h = c[2]
                long_side = max(w, h)
                est = 1036 / long_side * h / max(1, _line_count(plain[0])) / 1.6
                take_strips = est < KEEP_STRIPS[0] and long_side > KEEP_STRIPS[1]
            choice = "all" if (take_up and take_strips) else "upright" if take_up else "strips" if take_strips else "plain"
            md = plain[0]
            try:
                if choice == "upright":
                    md = up_md
                elif choice == "strips":
                    md = await self._read_strips(img, c, tmp)
                elif choice == "all":
                    src = tmp / "upright.png"
                    md = await self._read_full(src, plain, True, tmp)
            except Exception:  # noqa: BLE001 - an extra pass that fails falls back to the plain reading
                choice = "plain"
            return {"markdown": md, "choice": choice}
