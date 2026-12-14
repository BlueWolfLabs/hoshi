# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Page router: decides per page which Hoshi weights read it (camera photos -> 'photo', everything else -> 'base').
Decided from the page image alone. The decision model is a small tree ensemble stored as plain arrays (router.npz)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LONG = 1024


def _small(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = LONG / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img


def feats(img: np.ndarray) -> dict:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = _small(img[:, :, :3])
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0] * (100 / 255), lab[:, :, 1] - 128, lab[:, :, 2] - 128
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32) / 255
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f: dict = {"aspect": h / w}
    q = np.percentile(L, [1, 5, 25, 50, 75, 95, 99])
    for k, v in zip((1, 5, 25, 50, 75, 95, 99), q):
        f[f"L_p{k}"] = float(v)
    f["white_frac"] = float((g >= 245).mean())
    f["pure_frac"] = float((g >= 252).mean())
    f["black_frac"] = float((g <= 10).mean())
    paper = L >= q[4]
    f["paper_a"] = float(np.abs(A[paper]).mean())
    f["paper_b"] = float(B[paper].mean())
    f["paper_S"] = float(S[paper].mean())
    f["S_mean"] = float(S.mean())
    f["S_p90"] = float(np.percentile(S, 90))
    f["chroma_mean"] = float(np.sqrt(A * A + B * B).mean())
    bw = max(2, int(0.04 * min(h, w)))
    frame = np.ones((h, w), bool)
    frame[bw:-bw, bw:-bw] = False
    cen = np.zeros((h, w), bool)
    cen[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    for nm, m in (("frame", frame), ("centre", cen)):
        f[f"{nm}_L"] = float(L[m].mean())
        f[f"{nm}_Lstd"] = float(L[m].std())
        f[f"{nm}_S"] = float(S[m].mean())
        f[f"{nm}_white"] = float((g[m] >= 240).mean())
    f["frame_minus_centre_L"] = f["frame_L"] - f["centre_L"]
    sides = [L[:bw].mean(), L[-bw:].mean(), L[:, :bw].mean(), L[:, -bw:].mean()]
    f["side_min_L"] = float(min(sides))
    f["side_spread_L"] = float(max(sides) - min(sides))
    corners = [L[:bw * 2, :bw * 2].mean(), L[:bw * 2, -bw * 2:].mean(), L[-bw * 2:, :bw * 2].mean(), L[-bw * 2:, -bw * 2:].mean()]
    f["corner_min_L"] = float(min(corners))
    f["corner_spread_L"] = float(max(corners) - min(corners))
    k = max(3, (min(h, w) // 40) | 1)
    bg = cv2.dilate(L, np.ones((k, k), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), k)
    f["bg_std"] = float(bg.std())
    bq = np.percentile(bg, [5, 50, 95])
    f["bg_range"] = float(bq[2] - bq[0])
    f["bg_p50"] = float(bq[1])
    yy, xx = np.mgrid[0:h, 0:w]
    X = np.c_[np.ones(h * w), xx.ravel() / w, yy.ravel() / h]
    coef, *_ = np.linalg.lstsq(X[::7], bg.ravel()[::7], rcond=None)
    f["bg_plane_slope"] = float(np.hypot(coef[1], coef[2]))
    f["bg_plane_resid"] = float((bg.ravel()[::7] - X[::7] @ coef).std())
    hp = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    flat = (cv2.blur(g, (5, 5)) > 180) & (np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.CV_32F)) < 1.5)
    f["noise_flat"] = float(hp[flat].std()) if flat.sum() > 100 else 0.0
    f["flat_frac"] = float(flat.mean())
    f["lap_var"] = float(cv2.Laplacian(g, cv2.CV_32F).var())
    ed = cv2.Canny(g.astype(np.uint8), 60, 150)
    f["edge_frac"] = float((ed > 0).mean())
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sel = mag > np.percentile(mag, 90)
    ang = (np.degrees(np.arctan2(gy[sel], gx[sel])) % 90.0)
    d = np.minimum(ang, 90 - ang)
    wts = mag[sel]
    f["axis2_share"] = float(wts[d <= 2].sum() / max(wts.sum(), 1e-6))
    f["axis6_share"] = float(wts[d <= 6].sum() / max(wts.sum(), 1e-6))
    qc = (img // 16).reshape(-1, 3).astype(np.int32)
    f["log_colours"] = float(np.log1p(len(np.unique(qc[:, 0] * 256 + qc[:, 1] * 16 + qc[:, 2]))))
    hist = np.bincount(g.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    f["entropy"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    return f


class Router:
    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.features = [str(x) for x in self.z["features"]]
        self.threshold = float(self.z["threshold_p"])

    def _raw(self, x: np.ndarray) -> float:
        z = self.z
        s = float(z["baseline"][0])
        for t in range(len(z["offsets"]) - 1):
            o, i = int(z["offsets"][t]), 0
            while not z["leaf"][o + i]:
                v = x[z["feature"][o + i]]
                left = bool(z["nan_left"][o + i]) if np.isnan(v) else v <= z["threshold"][o + i]
                i = int(z["left"][o + i] if left else z["right"][o + i])
            s += float(z["value"][o + i])
        return s

    def p_photo(self, data: bytes) -> float:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return 0.0
        f = feats(img)
        return float(1.0 / (1.0 + np.exp(-self._raw(np.array([f[k] for k in self.features], float)))))

    def route(self, data: bytes) -> str:
        return "photo" if self.p_photo(data) >= self.threshold else "base"
