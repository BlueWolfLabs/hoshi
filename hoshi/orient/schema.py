# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
from dataclasses import dataclass, field


@dataclass
class Quality:
    blank: bool = False
    rotation: int = 0
    skew_deg: float = 0.0
    blur_score: float | None = None
    warnings: list = field(default_factory=list)
    orientation: dict | None = None
