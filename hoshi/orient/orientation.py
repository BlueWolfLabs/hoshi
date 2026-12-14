# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Upright vs upside-down decision for horizontal text (after the 90-degree and skew steps).

Every glyph of every text line is cut out as a small patch that spans the whole line band (so the patch also
shows WHERE the glyph sits: commas and periods at the bottom, descenders below the baseline, capitals and digits
reaching the top). A small MLP (numpy inference, weights in orient_v3.npz) scores upright vs. rotated by 180 deg;
the page decision is the mean over all glyphs.

"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PH, PW = 20, 14                       # patch height (line band + margins) and width
MODEL = Path(__file__).with_name("orient_v3.npz")
_W: dict | None = None


def glyph_patches(ink: np.ndarray, char_h: float, max_patches: int = 3000) -> np.ndarray:
    k = max(3, int(1.6 * char_h))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(closed)
    out = []
    H, W = ink.shape
    for x, y, w, h, area in st[1:]:
        if w < 3 * h or h < 0.5 * char_h or h > 3 * char_h:
            continue
        sub = ink[y:y + h, x:x + w]
        m, _, cs, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        cs = cs[1:]
        if len(cs) < 3:
            continue
        hh = cs[:, cv2.CC_STAT_HEIGHT]
        big = cs[hh >= 0.6 * np.median(hh)]
        if len(big) < 3:
            continue
        bt = float(np.median(big[:, cv2.CC_STAT_TOP])) + y
        bb = float(np.median(big[:, cv2.CC_STAT_TOP] + big[:, cv2.CC_STAT_HEIGHT])) + y
        bh = max(3.0, bb - bt)
        y0, y1 = int(round(bt - 0.35 * bh)), int(round(bb + 0.35 * bh))
        for cx, cy, cw, ch_, ca in cs:
            if ca < 3 or cw > 2.5 * bh:
                continue
            xc = x + cx + cw / 2
            x0, x1 = int(round(xc - 0.4 * bh)), int(round(xc + 0.4 * bh))
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 - x0 < 2:
                continue
            p = ink[y0:y1, x0:x1].astype(np.float32) / 255.0
            out.append(cv2.resize(p, (PW, PH), interpolation=cv2.INTER_AREA).ravel())
            if len(out) >= max_patches:
                return np.asarray(out, np.float32)
    return np.asarray(out, np.float32) if out else np.zeros((0, PH * PW), np.float32)


def rot180(X: np.ndarray) -> np.ndarray:
    return X.reshape(-1, PH, PW)[:, ::-1, ::-1].reshape(len(X), -1)


def _model() -> dict | None:
    global _W
    if _W is None and MODEL.exists():
        z = np.load(MODEL)
        _W = {k: z[k] for k in z.files}
    return _W


def glyph_logits(X: np.ndarray) -> np.ndarray:
    m = _model()
    if m is None or len(X) == 0:
        return np.zeros(len(X), np.float32)
    h = np.maximum(0, X @ m["W1"] + m["b1"])
    return (h @ m["W2"] + m["b2"]).ravel()


def upright_score(ink: np.ndarray, char_h: float, with_count: bool = False):
    """> 0 upright, < 0 upside down (mean over glyphs of tanh(logit(x)) - tanh(logit(rot180(x))))."""
    X = glyph_patches(ink, char_h, 1000)
    if len(X) == 0:
        return (0.0, 0) if with_count else 0.0
    s = float(np.mean(np.tanh(glyph_logits(X)) - np.tanh(glyph_logits(rot180(X)))))
    return (s, len(X)) if with_count else s
