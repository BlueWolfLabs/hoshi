# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Hoshi: document page -> Markdown.

    from hoshi import Hoshi
    ocr = Hoshi.from_pretrained()              # downloads the weights once (needs one GPU, ~24 GB for both weight sets)
    print(ocr.read("invoice.jpg"))             # Markdown: text, headings, HTML tables, LaTeX formulas
    pages = ocr.read_pdf("report.pdf")         # one Markdown string per page
"""
from __future__ import annotations

import asyncio
import io
import json
import threading
from pathlib import Path

from .chain import Chain
from .reader import Reader
from .router import Router

DEFAULT_REPO = "BlueWolfLabs/hoshi"


def _download(repo_or_dir: str, revision: str | None = None) -> Path:
    p = Path(repo_or_dir)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_or_dir, revision=revision))


class Hoshi:
    def __init__(self, base_dir: str, photo_dir: str | None = None, router_file: str | None = None,
                 photo: str | bool = "auto", gpu_memory_utilization: float = 0.42, max_concurrency: int = 100):
        """base_dir / photo_dir: model folders; photo='auto' routes camera photos to the photo weights,
        True / False forces one of them for every page"""
        self.dirs = {"base": base_dir, "photo": photo_dir}
        self.router = Router(router_file) if (router_file and photo == "auto" and photo_dir) else None
        self.photo = photo
        self.mem = gpu_memory_utilization
        self.max_concurrency = max_concurrency
        self._chains: dict[str, Chain] = {}
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="hoshi-loop").start()

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = DEFAULT_REPO, revision: str | None = None, **kw) -> "Hoshi":
        root = _download(repo_or_dir, revision)
        cfg = json.loads((root / "hoshi.json").read_text(encoding="utf-8"))
        base = root / cfg["base"] if (root / cfg["base"]).exists() else _download(cfg["base_repo"], cfg.get("base_revision"))
        photo = root / cfg["photo"]
        router = root / cfg["router"]
        return cls(str(base), str(photo) if photo.exists() else None, str(router) if router.exists() else None, **kw)

    # -- internals ------------------------------------------------------------------------------------------------
    def _which(self, image: bytes) -> str:
        if self.photo is True and self.dirs["photo"]:
            return "photo"
        if self.photo is False or not self.dirs["photo"]:
            return "base"
        return self.router.route(image) if self.router else "base"

    async def _chain(self, which: str) -> Chain:
        if which not in self._chains:
            from .engine import Engine
            from .vllm_plugin import engine_overrides
            self._chains[which] = Chain(Reader(Engine(self.dirs[which], self.mem, **engine_overrides()),
                                               self.max_concurrency))
        return self._chains[which]

    async def _read_many(self, images: list[bytes]) -> list[dict]:
        whichs = [self._which(i) for i in images]
        # Start every engine BEFORE any reading, one after the other. A second vLLM engine that starts after the first
        # one has read pages hangs on a 24 GB card (14.12.2026: CLI with a PDF, then a photo). In auto mode both weight
        # sets are started on the first call, so a later call never has to start one.
        need = list(dict.fromkeys(whichs))
        if self.photo == "auto" and self.dirs["photo"] and self.router:
            need = ["base", "photo"]
        for w in need:
            await self._chain(w)

        async def one(img, which):
            res = await (await self._chain(which)).read(img)
            return {**res, "weights": which}
        return await asyncio.gather(*(one(i, w) for i, w in zip(images, whichs)))

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    # -- public ---------------------------------------------------------------------------------------------------
    def read_images(self, images: list, details: bool = False) -> list:
        """page images (paths, bytes or PIL images) -> Markdown per page"""
        data = []
        for im in images:
            if isinstance(im, (bytes, bytearray)):
                data.append(bytes(im))
            elif hasattr(im, "save"):
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                data.append(buf.getvalue())
            else:
                data.append(Path(im).read_bytes())
        res = self._run(self._read_many(data))
        return res if details else [r["markdown"] for r in res]

    def close(self) -> None:
        """stop the vLLM engines (frees the GPU; a script that ends without it can wait on the engine processes)"""
        for ch in self._chains.values():
            try:
                ch.reader.model.shutdown()
            except Exception:  # noqa: BLE001 - best effort on the way out
                pass
        self._chains.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def read(self, image, details: bool = False):
        """one page image -> Markdown"""
        return self.read_images([image], details)[0]

    def read_pdf(self, pdf, pages: list[int] | None = None, details: bool = False) -> list:
        """PDF (path or bytes) -> Markdown per page (pages rendered at 200 dpi first)"""
        from .pages import render
        data = pdf if isinstance(pdf, (bytes, bytearray)) else Path(pdf).read_bytes()
        imgs = []
        for pg in render(bytes(data), pages):
            buf = io.BytesIO()
            pg.image.save(buf, format="PNG")
            imgs.append(buf.getvalue())
        return self.read_images(imgs, details)
