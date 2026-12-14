# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""One reading pass over one page: layout request, one request per region, clean-up, Markdown."""
from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass, field

from . import protocol as P
from .cleanup import clean_regions
from .markdown import page_markdown
from .pages import Page


@dataclass
class PageResult:
    markdown: str
    regions: list                                   # cleaned protocol.Region list (reading order)
    figures: dict = field(default_factory=dict)     # link target -> JPEG bytes of the figure
    empty_share: float = 0.0                        # share of regions without any text (for the retry rule)


class Reader:
    """reads pages with one model (anything with `async ask(image, prompt, decoding) -> str`)"""

    def __init__(self, model, max_concurrency: int = 100):
        self.model = model
        self.sem = asyncio.Semaphore(max_concurrency)

    async def _ask(self, image, prompt, decoding) -> str:
        async with self.sem:
            return await self.model.ask(image, prompt, decoding)

    async def read(self, page: Page, keep_figures: bool = False) -> PageResult:
        layout = await self._ask(P.layout_image(page.image), P.LAYOUT_PROMPT, P.LAYOUT_DECODING)
        regions = P.parse_layout(layout)
        jobs = P.region_images(page.image, regions)
        answers = await asyncio.gather(*(self._ask(img, *P.region_request(regions[i].label)) for i, img in jobs))
        for (i, _), text in zip(jobs, answers):
            regions[i].text = text
        regions = clean_regions(regions)

        figures = {}

        def image_ref(x0, y0, x1, y1):
            ref = f"image/{page.fingerprint}_{page.index}_{int(x0)}_{int(y0)}_{int(x1)}_{int(y1)}.jpeg"
            if keep_figures:
                s = page.scale
                crop = page.image.crop((int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s)))
                buf = io.BytesIO()
                crop.save(buf, format="JPEG")
                figures[ref] = buf.getvalue()
            return ref

        md, empty = page_markdown(regions, page.width, page.height, image_ref, with_empty_share=True)
        return PageResult(md, regions, figures, empty)
