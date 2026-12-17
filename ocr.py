"""DeepSeek-OCR-2 z wiersza poleceń (RTX 5090 Laptop, Windows, bez flash-attn).

Użycie:
  .\\ocr.ps1 plik.png [plik2.jpg ...] [--out wyniki] [--free]
  .\\ocr.ps1 dokument.pdf [--pages 1-3] [--dpi 200]

Domyślnie: dokument -> markdown z układem (<|grounding|>). --free: sam tekst.
Dekod idzie przez graf CUDA (fast_decode.py); --hf wraca do generate z HF.
Wyniki: <out>/<nazwa>/result.mmd, result_with_boxes.jpg, images/.
UI w przeglądarce: .\\ui.ps1 (app.py).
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
    ap.add_argument("--free", action="store_true", help="sam tekst, bez markdownu/układu")
    ap.add_argument("--pages", help="dla PDF, np. 1-3,7")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--hf", action="store_true", help="oryginalny (wolny) generate z HF")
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
