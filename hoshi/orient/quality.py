# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Preprocessing of scans and photos: page region, blank page, 90-degree rotation, skew, blur warning.

All analysis runs on a downscaled grey image (long side ANALYSIS_PX). Rotation:
  1. text direction (horizontal vs vertical) from the shape of smeared text lines,
  2. skew angle by projection-profile search (-15..15 deg),
  3. upright vs upside-down with a small linear classifier on text-line windows (see orientation.py).
Result: Quality(rotation = clockwise rotation the input HAS, i.e. the image must be turned back by it).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .schema import Quality

ANALYSIS_PX = 1400
BLUR_WARN = 0.31           # sharpness below this -> "strongly blurred" warning
# decision between our text cues and the pretrained page classifier:
# very confident text cues (many clearly oriented glyphs) win, otherwise the CNN overrides when at least this sure
CNN_OVERRIDE_P = 0.50
TEXT_CONF_TRUST = 200.0
BLANK_FULL_IMAGE_BLOBS = 200  # uncertain paper region: this many blobs in the whole image = text somewhere
BLANK_TEXTURE_BLOBS = 40     # up to this many blobs a page can still be empty paper with texture
BLANK_MAX_LINES = 0.3        # ... if it shows (almost) no text-line structure
BLANK_MAX_BLOBS = 3        # at most this many word-sized dark blobs -> blank page


@dataclass
class Analysis:
    gray: np.ndarray
    page_mask: np.ndarray
    ink: np.ndarray
    char_h: float


def _small_gray(img: np.ndarray, long_side: int = ANALYSIS_PX) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return g


def page_region(g: np.ndarray) -> np.ndarray:
    """Mask of the paper (largest bright region); for scans this is (almost) the whole image."""
    h, w = g.shape
    blur = cv2.GaussianBlur(g, (0, 0), max(h, w) / 150)
    _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if m.mean() > 0.92 * 255 or np.percentile(g, 5) > 150:   # scan: no dark background
        m = np.full_like(g, 255)
    else:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            m = np.where(lab == k, 255, 0).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    e = max(3, int(0.03 * min(h, w)))
    return cv2.erode(m, np.ones((e, e), np.uint8))


def background(g: np.ndarray, frac: float = 60.0) -> np.ndarray:
    """Paper brightness (large-scale blur), computed on a small copy for speed."""
    h, w = g.shape
    f = min(1.0, 400.0 / max(h, w))
    small = cv2.resize(g, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else g
    b = cv2.GaussianBlur(small, (0, 0), max(small.shape) / frac)
    if f < 1:
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return b.astype(np.float32) + 1


def ink_mask(g: np.ndarray, page: np.ndarray) -> np.ndarray:
    bg = background(g)
    norm = g.astype(np.float32) / bg
    ink = ((norm < 0.78) & (page > 0)).astype(np.uint8) * 255
    return ink


def _text_ccs(ink: np.ndarray):
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return np.zeros((0, 5), np.int32)
    st = st[1:]
    hh, ww, ar = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_AREA]
    ok = (hh >= 3) & (hh <= 80) & (ww <= 120) & (ar >= 6)
    return st[ok]


def analyse_image(img: np.ndarray) -> Analysis:
    g = _small_gray(img)
    page = page_region(g)
    ink = ink_mask(g, page)
    ccs = _text_ccs(ink)
    ch = float(np.median(np.maximum(ccs[:, cv2.CC_STAT_HEIGHT], ccs[:, cv2.CC_STAT_WIDTH]))) if len(ccs) else 8.0
    return Analysis(g, page, ink, max(4.0, ch))


def dark_fraction(a: Analysis) -> float:
    """Share of the page area that is clearly darker than the paper after light smoothing (blurred text counts,
    faint show-through and sensor noise do not)."""
    g = a.gray
    h, w = g.shape
    bg = cv2.GaussianBlur(g, (0, 0), max(h, w) / 60).astype(np.float32) + 1
    norm = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0) / bg
    m = a.page_mask > 0
    if not m.any():
        return 0.0
    return float(np.mean(norm[m] < 0.9))


def dark_blobs(a: Analysis) -> int:
    """Number of word/line sized dark blobs inside the page (borders excluded). Text - even blurred text - gives
    dozens to hundreds; empty pages with noise, stains or edge shadows give almost none."""
    g = a.gray
    h, w = g.shape
    norm = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0) / background(g)
    m = (norm < 0.92) & (a.page_mask > 0)
    ys, xs = np.nonzero(a.page_mask)
    if len(xs) == 0:
        return 0
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    by, bx = int(0.06 * (y1 - y0)), int(0.06 * (x1 - x0))
    inner = np.zeros_like(m)
    inner[y0 + by:y1 - by, x0 + bx:x1 - bx] = True
    n, lab, st, _ = cv2.connectedComponentsWithStats((m & inner).astype(np.uint8))
    st = st[1:]
    ok = (st[:, 4] >= 25) & (st[:, 4] <= 0.01 * h * w) & (st[:, 3] <= 0.05 * h)
    return int(ok.sum())


def line_structure(ink: np.ndarray, char_h: float) -> float:
    """Total length of smeared text lines (both text directions, after deskew), relative to the image width.
    Text pages: > 0.3; empty paper (also with texture, stains or shadows): ~0."""
    best = 0.0
    for vertical in (False, True):
        im = cv2.rotate(ink, cv2.ROTATE_90_CLOCKWISE) if vertical else ink
        sk = estimate_skew(im)
        im = rotate_image(im, -sk, border=0) if abs(sk) > 0.2 else im
        sc, _ = _line_blobs(im, char_h, True)
        best = max(best, sc / max(1, im.shape[1]))
    return best


def is_blank(a: Analysis) -> bool:
    """Empty page: (almost) no word-sized dark blobs; or a few blobs (paper texture, photo background) without
    any line structure."""
    nb = dark_blobs(a)
    if a.page_mask.mean() < 0.6 * 255:
        # the paper region may be wrong (dark page designs, photos): text anywhere in the image means not blank
        full = Analysis(a.gray, np.full_like(a.page_mask, 255), a.ink, a.char_h)
        if dark_blobs(full) >= BLANK_FULL_IMAGE_BLOBS:
            return False
    if nb > BLANK_TEXTURE_BLOBS:
        return False
    if nb > BLANK_MAX_BLOBS:
        return line_structure(a.ink, a.char_h) < BLANK_MAX_LINES
    return True


def _line_blobs(ink: np.ndarray, ch: float, horizontal: bool):
    k = max(3, int(1.6 * ch))
    ker = np.ones((1, k), np.uint8) if horizontal else np.ones((k, 1), np.uint8)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, ker)
    n, lab, st, _ = cv2.connectedComponentsWithStats(closed)
    st = st[1:]
    w, h = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    long_, short = (w, h) if horizontal else (h, w)
    sel = (long_ > 4 * short) & (short >= 0.5 * ch) & (short <= 3 * ch)
    return float(np.sum(long_[sel])), st[sel] if horizontal else None


def text_is_vertical(a: Analysis) -> bool:
    sh, _ = _line_blobs(a.ink, a.char_h, True)
    sv, _ = _line_blobs(a.ink, a.char_h, False)
    return sv > sh


def estimate_skew(ink: np.ndarray, max_deg: float = 15.0) -> float:
    """Skew of the text lines (deg, OpenCV convention: positive = counter-clockwise); undo with -skew."""
    ys, xs = np.nonzero(ink)
    if len(xs) < 200:
        return 0.0
    if len(xs) > 60000:
        idx = np.random.default_rng(0).choice(len(xs), 60000, replace=False)
        xs, ys = xs[idx], ys[idx]
    cx, cy = xs.mean(), ys.mean()
    xs = xs - cx
    ys = ys - cy
    H = ink.shape[0] + ink.shape[1]

    def score(deg):
        t = np.deg2rad(deg)
        y = ys * np.cos(t) - xs * np.sin(t)     # y after rotating the points by +deg (counter-clockwise)
        hist = np.bincount((y + H).astype(np.int64), minlength=2 * H)
        return float(np.sum(hist.astype(np.float64) ** 2))

    grid = np.arange(-max_deg, max_deg + 0.01, 0.5)
    best = max(grid, key=score)
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    best = max(fine, key=score)
    return -float(best)   # the search angle that levels the lines is the negative skew


def rotate_image(img: np.ndarray, deg: float, border=255) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    bv = border if img.ndim == 2 else (border,) * 3
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)


def sharpness(a: Analysis) -> float:
    """Contrast-normalised edge strength of the page area at a fixed page scale (lower = blurrier)."""
    g = a.gray
    ys, xs = np.nonzero(a.page_mask)
    if len(xs) == 0:
        return 0.0
    crop = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = 1000.0 / max(1, min(crop.shape))
    crop = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    lo, hi = np.percentile(crop, 2), np.percentile(crop, 98)
    contrast = max(10.0, float(hi - lo))
    return float(np.percentile(mag, 99.5) / (4.0 * contrast))


UPRIGHT_CHAR_PX = 18.0


def upright_ink(img: np.ndarray, a: Analysis, vertical: bool, skew: float) -> tuple[np.ndarray, float]:
    """Ink mask of the page at a resolution where characters are ~UPRIGHT_CHAR_PX high (punctuation must stay
    visible for the upright test), turned horizontal and deskewed."""
    H, W = img.shape[:2]
    s0 = a.gray.shape[0] / H
    ys, xs = np.nonzero(a.page_mask)
    if len(xs) == 0:
        return a.ink, a.char_h
    x0, x1 = int(xs.min() / s0), int((xs.max() + 1) / s0)
    y0, y1 = int(ys.min() / s0), int((ys.max() + 1) / s0)
    g = img if img.ndim == 2 else cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if img.ndim == 2:
        g = g[y0:y1, x0:x1]
    char_full = a.char_h / s0
    f = min(1.2, UPRIGHT_CHAR_PX / max(1.0, char_full))
    if abs(f - 1) > 0.05:
        g = cv2.resize(g, (max(8, int(g.shape[1] * f)), max(8, int(g.shape[0] * f))),
                       interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    ink = ink_mask(g, np.full_like(g, 255))
    if vertical:
        ink = cv2.rotate(ink, cv2.ROTATE_90_CLOCKWISE)
    if abs(skew) > 0.2:
        ink = rotate_image(ink, -skew, border=0)
    return ink, char_full * f


def analyse(img: np.ndarray) -> Quality:
    from .orientation import upright_score
    q = Quality()
    a = analyse_image(img)
    if is_blank(a):
        q.blank = True
        q.warnings.append("blank page (no text found; if the page is not empty it is too blurred or faint to read)")
        return q
    # text direction: smeared line blobs after deskewing each candidate (strong skew hides the lines otherwise)
    score, skews = {}, {}
    for vertical in (False, True):
        ink = cv2.rotate(a.ink, cv2.ROTATE_90_CLOCKWISE) if vertical else a.ink
        skews[vertical] = estimate_skew(ink)      # skew present in the image (deg, counter-clockwise positive)
        ink = rotate_image(ink, -skews[vertical], border=0) if abs(skews[vertical]) > 0.2 else ink
        score[vertical], _ = _line_blobs(ink, a.char_h, True)
    cands = [score[True] > score[False]]
    if min(score.values()) > 0.25 * max(score.values()):     # unclear: let the glyph model decide
        cands = [False, True]
    best = None
    for vertical in cands:
        skew = skews[vertical]
        ink_d, ch = upright_ink(img, a, vertical, skew)
        up, n = upright_score(ink_d, ch, with_count=True)
        conf = n * abs(up)
        if best is None or conf > best[0]:
            best = (conf, vertical, skew, up)
    conf_ours, vertical, skew, up = best
    corr_cw = (90 if vertical else 0) + (180 if up < 0 else 0)
    rot_ours = (360 - corr_cw) % 360
    q.rotation = rot_ours
    detail = {"text_cues": rot_ours, "text_conf": round(float(conf_ours), 1)}
    from . import cnn_orientation as CNN
    if CNN.available():
        rot_cnn, p_cnn = CNN.predict(img)
        detail.update({"cnn": rot_cnn, "cnn_p": round(p_cnn, 4)})
        if rot_cnn != rot_ours and p_cnn >= CNN_OVERRIDE_P and conf_ours < TEXT_CONF_TRUST:
            q.rotation = rot_cnn
            vertical = rot_cnn in (90, 270)
            skew = skews[vertical]
        detail["decided_by"] = "agree" if rot_cnn == rot_ours else ("cnn" if q.rotation == rot_cnn else "text_cues")
    q.orientation = detail
    q.skew_deg = round(skew, 2)
    q.blur_score = round(sharpness(a), 4)
    if q.blur_score < BLUR_WARN:
        q.warnings.append("strongly blurred - text may be unreadable, please rescan")
    if abs(q.skew_deg) > 3:
        q.warnings.append(f"page is skewed by {q.skew_deg:.1f} deg (corrected)")
    if q.rotation:
        q.warnings.append(f"page was rotated by {q.rotation} deg (corrected)")
    return q


def normalise(img: np.ndarray, q: Quality) -> np.ndarray:
    """Turns the image upright and deskews it according to the analysis."""
    k = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}.get(q.rotation)
    out = cv2.rotate(img, k) if k is not None else img
    if abs(q.skew_deg) > 0.2:
        out = rotate_image(out, -q.skew_deg)
    return out
