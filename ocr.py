"""DeepSeek-OCR-2 command line (Windows, RTX 50-series, no flash-attn).

Usage:
  .\\ocr.ps1 file.png [file2.jpg ...] [--out wyniki] [--free]
  .\\ocr.ps1 document.pdf [--pages 1-3] [--dpi 200]

Default: document -> Markdown with layout (<|grounding|>). --free: plain text.
Decoding runs through a CUDA Graph (fast_decode.py); --hf uses the original
Hugging Face generate.
Results: <out>/<name>/result.mmd, result_with_boxes.jpg, images/.
Browser app: .\\ui.ps1 (app.py).
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch

from ocr_core import OCR, pdf_to_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="wyniki")
    ap.add_argument("--free", action="store_true", help="plain text, no Markdown/layout")
    ap.add_argument("--pages", help="PDF pages, e.g. 1-3,7")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--hf", action="store_true", help="original (slow) Hugging Face generate")
    args = ap.parse_args()

    ocr = OCR(fast=not args.hf)
    with tempfile.TemporaryDirectory() as tmp:
        images = []
        for inp in args.inputs:
            if inp.lower().endswith(".pdf"):
                images += pdf_to_images(inp, args.pages, args.dpi, tmp)
            else:
                images.append(Path(inp))
        for img in images:
            out_dir = Path(args.out) / img.stem
            t0 = time.perf_counter()
            ocr.run(img, out_dir, free=args.free)
            torch.cuda.synchronize()
            print(f"\n[{img.name}] {time.perf_counter() - t0:.1f} s -> {out_dir}", file=sys.stderr)
    print(f"Szczyt VRAM: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()
