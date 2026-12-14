# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Hoshi - open-weights document reader by Blue Wolf Labs (page image -> Markdown)."""
__version__ = "1.0.0"


def __getattr__(name):
    if name == "Hoshi":
        from .api import Hoshi
        return Hoshi
    raise AttributeError(name)
