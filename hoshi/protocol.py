# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""How the reading model is asked: the two-step protocol of the base model (page layout first, then one request per
region), its prompts and decoding settings, and the parsing of the layout answer.

The prompt texts and the region labels are the interface the model was trained on (they are given by the model's
weights, not by any program). Everything else here is our own code.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------------------------------------------------
# Interface of the model
# ---------------------------------------------------------------------------------------------------------------------
SYSTEM_PROMPT = "You are a helpful assistant."
LAYOUT_PROMPT = "\nAnalyze the image layout."
LAYOUT_SIZE = (1036, 1036)          # the layout request always sees the page squeezed to this size

_TEXT_PROMPT = "\nPlease output the text content from the image."
REGION_PROMPTS = {
    "text": _TEXT_PROMPT,
    "table": "\nThis is the image of a table. Please output the table in OTSL format.",
    "equation": "\nPlease write out the expression of the formula in the image using LaTeX format.",
    "code": "\nThe image contains a code snippet, please output the parsing result.",
    "seal": "\nSeal Recognition:",
    "char": "\nThis is a scientific figure. Please extract the table implied by this figure.",
}

# every region label the model can emit
LABELS = frozenset("""text title table image code algorithm header footer page_number page_footnote aside_text equation
equation_block ref_text list phonetic table_caption image_caption code_caption table_footnote image_footnote unknown
seal char""".split())

NOT_READ = frozenset({"image", "list", "equation_block"})      # regions that get no second request

MAX_MODEL_LEN = 16384
NO_REPEAT_NGRAM = 100
MAX_PAGE_PIXELS = 64_000_000
MIN_REGION_EDGE = 28
MAX_REGION_RATIO = 50


@dataclass(frozen=True)
class Decoding:
    """greedy decoding; the penalties differ per region kind"""
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    def vllm_kwargs(self) -> dict:
        return dict(temperature=0.0, top_p=0.01, top_k=1, presence_penalty=self.presence_penalty,
                    frequency_penalty=self.frequency_penalty, repetition_penalty=1.0, max_tokens=MAX_MODEL_LEN,
                    extra_args={"no_repeat_ngram_size": NO_REPEAT_NGRAM, "debug": False})


LAYOUT_DECODING = Decoding()
_DENSE = Decoding(presence_penalty=1.0, frequency_penalty=0.005)     # tables, figures-as-tables, seals
_PROSE = Decoding(presence_penalty=1.0, frequency_penalty=0.05)


def region_request(label: str) -> tuple[str, Decoding]:
    """prompt and decoding for one region (labels without an own prompt are read as plain text)"""
    prompt = REGION_PROMPTS.get(label, _TEXT_PROMPT)
    return prompt, (_DENSE if label in ("table", "char", "seal") else _PROSE)


def chat_messages(prompt: str) -> list[dict]:
    """the chat sent with every request: system line, then the image, then the instruction"""
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]


# ---------------------------------------------------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Region:
    label: str
    box: list[float]                    # x, y pairs in 0..1 (2 points = rectangle, more = polygon)
    turn: int | None = None             # 0 / 90 / 180 / 270: how far the content is turned on the page
    text: str | None = None             # the model's reading of the region (after clean-up)
    extra: dict = field(default_factory=dict)


_TURNS = (("up", 0), ("right", 90), ("down", 180), ("left", 270))
_LINE = re.compile(r"<box:([\d\s]+)><label:(\w+)><([^>]+)>")


def _coords(raw: str) -> list[float] | None:
    """'x y x y ...' on the model's 0..1000 grid -> fractions. The largest x and the largest y are capped at 999
    (unless the same value is also the smallest)."""
    try:
        v = [int(t) for t in raw.split()]
    except ValueError:
        return None
    if len(v) < 4 or len(v) % 2 or min(v) < 0 or max(v) > 1000:
        return None
    xs, ys = v[0::2], v[1::2]
    lo_x, hi_x, lo_y, hi_y = min(xs), max(xs), min(ys), max(ys)
    out = []
    for x, y in zip(xs, ys):
        out.append((x if x == lo_x or x != hi_x else min(x, 999)) / 1000.0)
        out.append((y if y == lo_y or y != hi_y else min(y, 999)) / 1000.0)
    return out


def parse_layout(answer: str) -> list[Region]:
    """one region per line '<box:...><label:...><up|right|down|left>'; malformed lines are left out"""
    regions = []
    for line in answer.split("\n"):
        m = _LINE.fullmatch(line.strip())
        if not m:
            continue
        label = m.group(2).lower()
        if label not in LABELS:
            continue
        box = _coords(m.group(1))
        if box is None:
            continue
        turn = next((deg for word, deg in _TURNS if word in m.group(3)), None)
        regions.append(Region(label, box, turn))
    return regions


# ---------------------------------------------------------------------------------------------------------------------
# Images sent to the model
# ---------------------------------------------------------------------------------------------------------------------
def as_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "P":
        img = img.convert("RGBA")
    return img if img.mode == "RGB" else img.convert("RGB")


def layout_image(page: Image.Image) -> Image.Image:
    return as_rgb(page).resize(LAYOUT_SIZE, Image.Resampling.BICUBIC)


def _fit_region(img: Image.Image) -> Image.Image:
    """pad very long strips to at most 1:50 (white, centred) and enlarge tiny regions to a 28 px short side"""
    w, h = img.size
    if max(w, h) / min(w, h) > MAX_REGION_RATIO:
        nw, nh = (w, math.ceil(w / MAX_REGION_RATIO)) if w > h else (math.ceil(h / MAX_REGION_RATIO), h)
        canvas = Image.new(img.mode, (nw, nh), (255, 255, 255))
        canvas.paste(img, (int((nw - w) / 2), int((nh - h) / 2)))
        img, w, h = canvas, nw, nh
    if min(w, h) < MIN_REGION_EDGE:
        f = MIN_REGION_EDGE / min(w, h)
        img = img.resize((math.ceil(w * f), math.ceil(h * f)), Image.Resampling.BICUBIC)
    return img


def region_images(page: Image.Image, regions: list[Region]) -> list[tuple[int, Image.Image]]:
    """(index into regions, image to read) for every region that gets its own request"""
    page = as_rgb(page)
    w, h = page.size
    if w * h > MAX_PAGE_PIXELS:
        s = (MAX_PAGE_PIXELS / (w * h)) ** 0.5
        page = page.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.BILINEAR)
        w, h = page.size
    arr = None
    out = []
    for i, r in enumerate(regions):
        if r.label in NOT_READ:
            continue
        # pixel corners; float32 arithmetic and truncation towards zero as the model saw it in training and measurement
        pts = np.asarray(r.box, dtype=np.float32).reshape(-1, 2) * np.asarray([w, h], dtype=np.float32)
        pts = pts.astype(np.int32)
        try:
            if len(pts) == 2:
                crop = page.crop((pts[0][0], pts[0][1], pts[1][0], pts[1][1]))
            else:
                import cv2
                if arr is None:
                    arr = np.array(page)
                x, y, cw, ch = cv2.boundingRect(pts)
                part = arr[y:y + ch, x:x + cw]
                mask = np.zeros((ch, cw), dtype=np.uint8)
                cv2.fillPoly(mask, [pts - np.asarray([x, y], dtype=np.int32)], 255)
                crop = Image.fromarray(cv2.bitwise_and(part, part, mask=mask))
        except Exception:  # noqa: BLE001 - a region that cannot be cut is skipped (stays unread)
            continue
        if crop.width < 1 or crop.height < 1:
            continue
        if r.turn in (90, 180, 270):
            crop = crop.rotate(r.turn, expand=True)
        out.append((i, _fit_region(crop)))
    return out
