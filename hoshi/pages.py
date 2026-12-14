# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Input files -> page images as the reader sees them.

An image is first placed on a one-page PDF (1 pixel = 1 point) and that page is rendered again at 200 dpi, at most
3500 px on the long side. This round trip is kept on purpose: the model was measured on pages prepared exactly this
way, and the resampling changes what it sees.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageOps

RENDER_DPI = 200
MAX_RENDER_SIDE = 3500


@dataclass
class Page:
    image: Image.Image          # rendered page
    width: int                  # page size in PDF points (= pixels of the input image)
    height: int
    scale: float                # rendered pixels per point
    index: int = 0

    @property
    def fingerprint(self) -> str:
        return hashlib.md5(self.image.tobytes()).hexdigest().upper()


def _is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-" or data.lstrip()[:5] == b"%PDF-"


def image_to_pdf(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img) or img
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PDF")
    return buf.getvalue()


def _repack(pdf: bytes) -> bytes:
    """copy the pages into a fresh document (as the measured pipeline did); on any error the input is used as is"""
    import pypdfium2 as pdfium
    src = pdfium.PdfDocument(pdf)
    dst = pdfium.PdfDocument.new()
    try:
        for i in range(len(src)):
            try:
                dst.import_pages(src, pages=[i])
            except Exception:  # noqa: BLE001 - a broken page is left out
                pass
        buf = io.BytesIO()
        dst.save(buf)
        out = buf.getvalue()
    except Exception:  # noqa: BLE001
        out = pdf
    src.close()
    dst.close()
    return out


def render(pdf: bytes, pages: list[int] | None = None) -> list[Page]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(_repack(pdf))
    out = []
    try:
        todo = range(len(doc)) if pages is None else [i for i in pages if 0 <= i < len(doc)]   # pages past the end are skipped
        for k, i in enumerate(todo):
            pg = doc[i]
            w, h = pg.get_size()
            s = RENDER_DPI / 72
            if max(w, h) * s > MAX_RENDER_SIDE:
                s = MAX_RENDER_SIDE / max(w, h)
            bmp = pg.render(scale=s)
            img = bmp.to_pil()
            try:
                bmp.close()
            except Exception:  # noqa: BLE001
                pass
            out.append(Page(img, int(w), int(h), s, k))
    finally:
        doc.close()
    return out


def load(source: str | bytes | Image.Image, pages: list[int] | None = None) -> list[Page]:
    """a file path, raw bytes (image or PDF) or a PIL image -> rendered pages"""
    if isinstance(source, Image.Image):
        buf = io.BytesIO()
        source.save(buf, format="PNG")
        data = buf.getvalue()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        with open(source, "rb") as f:
            data = f.read()
    return render(data if _is_pdf(data) else image_to_pdf(data), pages)
