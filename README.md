# Hoshi

**Hoshi** is a compact document reader from [Blue Wolf Labs](https://bluewolflabs.ai). It turns page images and PDFs
into clean Markdown: text in reading order, headings, lists, tables as HTML and formulas as LaTeX.

- **Open weights** under the [Hoshi License](LICENSE). Free for individuals, researchers and companies with up to
  US$30,000 revenue per month. Not open source: see the license for the limits.
- **Small**: 1.47 billion parameters. Runs on one 24 GB GPU.
- **Works on camera photos** of documents as well as scans and digital PDFs. Pages that are turned or skewed are
  straightened before reading.
- **Weights** on Hugging Face: [BlueWolfLabs/hoshi](https://huggingface.co/BlueWolfLabs/hoshi). This repository holds the
  `hoshi-ocr` package that reads with them.

## Benchmark

On the official [PureDocBench leaderboard](https://zhihengli-casia.github.io/PureDocBench/leaderboard.html)
(84 models, listed on 13 December 2026), Hoshi is **#2 of 84 on the Clean track with 88.49**, behind only our hosted
model Tsuki, with 1.47B parameters. Overall it scores **79.93**, on par with GLM-5.3-Flash (321B total parameters). PureDocBench has
1,475 pages, each as a clean file, a scan and a camera photo; the overall score is the mean over the three.

| Model | Parameters | Clean | Scanned | Photo | Overall |
|---|---|---|---|---|---|
| Tsuki (Blue Wolf Labs, hosted only) | | **89.01** | 82.01 | 72.56 | 81.19 |
| **Hoshi** (this repository) | **1.47B** | **88.49** | 80.44 | 70.86 | 79.93 |
| TeleOCR (the base of Hoshi) | | 87.16 | 79.40 | 69.08 | 78.55 |
| GLM-5.3-Flash | 321B total, 18B active | 83.04 | 81.03 | 74.99 | 79.69 |

Our two entries are marked author-reported on the leaderboard: we ran the benchmark with its own evaluator against
the ground truth of 28 July 2026, the version the other scores use. Hoshi and GLM-5.3-Flash are within noise of each
other, so we call that on par. No benchmark page was used for training.

## Quick start

```bash
pip install "hoshi-ocr[gpu] @ git+https://github.com/BlueWolfLabs/hoshi"
```

```python
from hoshi import Hoshi

ocr = Hoshi.from_pretrained()            # downloads the weights once
print(ocr.read("invoice.jpg"))           # one page image -> Markdown
pages = ocr.read_pdf("report.pdf")       # one Markdown string per PDF page
```

From the command line:

```bash
hoshi scan1.jpg report.pdf --out results/
```

Needs Linux, Python 3.10+ and one NVIDIA GPU with at least 24 GB memory (for example L4, A10, RTX 4090).

## What is in this repository

| Folder / file | What it is |
|---|---|
| `base/` | Reading weights for scans and digital documents: TeleOCR, unchanged (Apache-2.0) |
| `photo/` | Reading weights for camera photos: TeleOCR adapted by Blue Wolf Labs |
| `page_router.npz` | Small built-in check that sends each page to `base/` or `photo/` |
| `hoshi.json` | Tells the `hoshi-ocr` package where everything is |
| `LICENSE`, `NOTICE`, `licenses/` | Hoshi License, attributions, third-party licenses |

You can force one set of weights for every page with `Hoshi.from_pretrained(photo=True)` or `photo=False`.

Using the weights with plain vLLM (0.11) instead of the package: install `hoshi-ocr[gpu]` (it registers the model class
`HoshiForConditionalGeneration` with vLLM) and start vLLM with
`--hf-overrides '{"architectures": ["HoshiForConditionalGeneration"]}'`. Without it vLLM builds the wrong language model
and the engine does not start. The page router and the reading steps (tables, formulas, layout) are only in the package.

## Output

Markdown per page. Tables are HTML `<table>` blocks, formulas are LaTeX between `$$ ... $$` (display) or `$ ... $`
(inline). Pass `details=True` to `read`, `read_images` or `read_pdf` to also get which weights read each page.

## Limits

- Hoshi reads one page at a time. It does not do cross-page table merging or document-level summaries.
- Handwriting, very low-resolution photos and heavily stylised layouts are harder and give weaker results.
- Like every model, Hoshi can make reading mistakes. Check important numbers before you rely on them.

## Hosted API

No GPU? The same Hoshi runs as a hosted API at [bluewolflabs.ai](https://bluewolflabs.ai), together with Tsuki, our
most exact model. The first 100 pages are free.

## License

Hoshi is released under the **Hoshi License 1.0** ([LICENSE](LICENSE)). In short, and the license text decides:

- Free to use, change and share **if** your organisation (with all its affiliates) has not had more than US$30,000
  revenue in any month of the last 12 months. Above that, you need a commercial license from Blue Wolf Labs.
- You may **not** offer Hoshi to others as a hosted service or API, and you may **not** sell Hoshi or anything derived
  from it.
- When you share Hoshi or a derivative, include the license, the NOTICE file and the line "Built with Hoshi".

Hoshi builds on [TeleOCR](https://huggingface.co/StarDoc-AI/TeleOCR) by China Telecom AI Technology Co., Ltd.,
licensed under the Apache License 2.0. The TeleOCR weights in `base/` are unchanged and stay under Apache-2.0. See
[NOTICE](NOTICE) for all third-party components.

Commercial licenses and questions: contact us on [bluewolflabs.ai](https://bluewolflabs.ai).
