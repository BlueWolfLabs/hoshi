# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""hoshi <file> [<file> ...] [--out DIR] [--weights REPO_OR_DIR] [--photo auto|on|off]
Reads page images or PDFs and writes one Markdown file per input (PDF pages separated by a blank line and '---')."""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(prog="hoshi", description="Hoshi document reader: page images / PDFs -> Markdown")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--weights", default="BlueWolfLabs/hoshi")
    ap.add_argument("--photo", default="auto", choices=["auto", "on", "off"])
    a = ap.parse_args()
    from .api import Hoshi
    ocr = Hoshi.from_pretrained(a.weights, photo={"auto": "auto", "on": True, "off": False}[a.photo])
    try:
        for f in map(Path, a.files):
            md = "\n\n---\n\n".join(ocr.read_pdf(f)) if f.suffix.lower() == ".pdf" else ocr.read(f)
            if a.out:
                Path(a.out).mkdir(parents=True, exist_ok=True)
                (Path(a.out) / f"{f.stem}.md").write_text(md, encoding="utf-8")
            else:
                print(md, flush=True)
    finally:
        ocr.close()


if __name__ == "__main__":
    main()
