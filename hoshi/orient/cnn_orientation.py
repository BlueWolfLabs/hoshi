# Copyright 2026 Blue Wolf Labs (numpy port). docTR weights: Copyright Mindee, Apache-2.0.
"""Page orientation with docTR's pretrained classifier, run in plain numpy/OpenCV (no torch at runtime).

Model: mobilenet_v3_small_page_orientation from docTR (Mindee), weights v0.8.1
  https://doctr-static.mindee.com/models?id=v0.8.1/mobilenet_v3_small_page_orientation-8e60325c.pt
  Licence: Apache-2.0 (https://github.com/mindee/doctr/blob/main/LICENSE, copy in DOCTR_LICENSE.txt)
Architecture = torchvision mobilenet_v3_small(num_classes=4); input 512x512 RGB, aspect kept, zero padded,
normalised with mean (0.694, 0.695, 0.693) / std (0.299, 0.296, 0.301). Classes [0, -90, 180, 90]; the class angle
modulo 360 is the clockwise rotation the page HAS.

The weights were converted once to numpy (BatchNorm folded into the convolutions).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name("doctr_page_orientation.npz")
MEAN = np.array([0.694, 0.695, 0.693], np.float32)
STD = np.array([0.299, 0.296, 0.301], np.float32)
CLASSES = [0, -90, 180, 90]
# torchvision mobilenet_v3_small: (in, kernel, expanded, out, use_se, activation, stride)
CFG = [(16, 3, 16, 16, True, "RE", 2), (16, 3, 72, 24, False, "RE", 2), (24, 3, 88, 24, False, "RE", 1),
       (24, 5, 96, 40, True, "HS", 2), (40, 5, 240, 40, True, "HS", 1), (40, 5, 240, 40, True, "HS", 1),
       (40, 5, 120, 48, True, "HS", 1), (48, 5, 144, 48, True, "HS", 1), (48, 5, 288, 96, True, "HS", 2),
       (96, 5, 576, 96, True, "HS", 1), (96, 5, 576, 96, True, "HS", 1)]
_W: dict | None = None


def _hswish(x):
    return x * np.clip(x + 3, 0, 6) / 6


def _hsig(x):
    return np.clip(x + 3, 0, 6) / 6


def _act(x, kind):
    return np.maximum(x, 0) if kind == "RE" else _hswish(x)


def _conv1x1(x, w, b):
    # x: (C, H, W), w: (O, C)
    c, h, ww = x.shape
    return (w @ x.reshape(c, -1) + b[:, None]).reshape(w.shape[0], h, ww)


def _depthwise(x, w, b, stride):
    # w: (C, k, k); torch conv = cross-correlation with zero padding (k-1)//2
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        out[c] = cv2.filter2D(x[c], -1, w[c], borderType=cv2.BORDER_CONSTANT)
    out += b[:, None, None]
    if stride == 2:
        out = out[:, ::2, ::2]
    return np.ascontiguousarray(out)


def _stem(x, w, b):
    # full 3x3 conv 3 -> 16, stride 2
    out = np.zeros((w.shape[0],) + x.shape[1:], np.float32)
    for o in range(w.shape[0]):
        for i in range(w.shape[1]):
            out[o] += cv2.filter2D(x[i], -1, w[o, i], borderType=cv2.BORDER_CONSTANT)
        out[o] += b[o]
    return np.ascontiguousarray(out[:, ::2, ::2])


def _load():
    global _W
    if _W is None:
        if not WEIGHTS.exists():
            return None
        z = np.load(WEIGHTS)
        _W = {k: z[k] for k in z.files}
    return _W


def available() -> bool:
    return _load() is not None


def preprocess(img: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = rgb.shape[:2]
    s = 512 / max(h, w)
    rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((512, 512, 3), np.float32)
    y0, x0 = (512 - rgb.shape[0]) // 2, (512 - rgb.shape[1]) // 2
    canvas[y0:y0 + rgb.shape[0], x0:x0 + rgb.shape[1]] = rgb.astype(np.float32) / 255.0
    canvas = (canvas - MEAN) / STD
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)).astype(np.float32)


def logits(img: np.ndarray) -> np.ndarray:
    W = _load()
    x = preprocess(img)
    x = _hswish(_stem(x, W["f0_w"], W["f0_b"]))
    for k, (cin, ks, exp, cout, se, act, stride) in enumerate(CFG):
        p = f"b{k + 1}_"
        inp = x
        if exp != cin:
            x = _act(_conv1x1(x, W[p + "exp_w"], W[p + "exp_b"]), act)
        x = _act(_depthwise(x, W[p + "dw_w"], W[p + "dw_b"], stride), act)
        if se:
            s = x.mean(axis=(1, 2))
            s = np.maximum(W[p + "se1_w"] @ s + W[p + "se1_b"], 0)
            s = _hsig(W[p + "se2_w"] @ s + W[p + "se2_b"])
            x = x * s[:, None, None]
        x = _conv1x1(x, W[p + "pr_w"], W[p + "pr_b"])
        if stride == 1 and cin == cout:
            x = x + inp
    x = _hswish(_conv1x1(x, W["f12_w"], W["f12_b"]))
    v = x.mean(axis=(1, 2))
    v = _hswish(W["c0_w"] @ v + W["c0_b"])
    return W["c3_w"] @ v + W["c3_b"]


def predict(img: np.ndarray) -> tuple[int, float]:
    """-> (clockwise rotation the page has, softmax probability of that class)."""
    lg = logits(img).astype(np.float64)
    p = np.exp(lg - lg.max())
    p /= p.sum()
    k = int(p.argmax())
    return CLASSES[k] % 360, float(p[k])
