"""Shared OCR core for the CLI (ocr.py) and the browser app (app.py).

The model is loaded once. Each page goes through the Hugging Face
`model.infer` with save_results=False, and the raw output is captured from
`generate`. Results are saved here rather than by the original code, because
the original calls `eval()` on model output: always on box coordinates, and on
the whole output when it contains `line_type`. Here a regular expression parses
the coordinates, and the `line_type` branch (geometry plots) is skipped.
"""
import gc
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import AutoModel, AutoTokenizer

import fast_decode

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
PROMPT_MD = "<image>\n<|grounding|>Convert the document to markdown. "
PROMPT_FREE = "<image>\nFree OCR. "
STOP = "<｜end▁of▁sentence｜>"
REF = re.compile(r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)", re.DOTALL)
NUM = re.compile(r"-?\d+(?:\.\d+)?")
PALETTE = {
    "title": (200, 30, 30), "sub_title": (220, 90, 20), "text": (30, 90, 200),
    "table": (20, 150, 70), "image": (150, 40, 180), "equation": (190, 140, 0),
    "image_caption": (120, 80, 160), "table_caption": (40, 120, 90),
}


@dataclass
class PageResult:
    markdown: str        # markdown with images/N.jpg links
    raw: str             # raw model output (with ref/det tags)
    boxes: Path | None   # page image with layout boxes
    images: list[Path]   # cropped figures, in link order


def load_page_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img) or img
    return img.convert("RGB")


def parse_boxes(det, w, h):
    vals = [float(v) for v in NUM.findall(det)]
    out = []
    for i in range(0, len(vals) - 3, 4):
        x1, y1, x2, y2 = vals[i:i + 4]
        box = (int(x1 / 999 * w), int(y1 / 999 * h), int(x2 / 999 * w), int(y2 / 999 * h))
        if box[2] > box[0] and box[3] > box[1]:
            out.append(box)
    return out


def postprocess(raw, image, out_dir):
    """Raw output -> markdown + page image with boxes + cropped figures."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    w, h = image.size
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)
    font = ImageFont.load_default(size=max(14, w // 80))
    md = raw
    crops = []
    for full, label, det in REF.findall(raw):
        boxes = parse_boxes(det, w, h)
        color = PALETTE.get(label, (90, 90, 90))
        for (x1, y1, x2, y2) in boxes:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=4 if label == "title" else 2)
            draw2.rectangle([x1, y1, x2, y2], fill=color + (24,))
            ty = max(0, y1 - font.size - 2)
            tb = draw.textbbox((x1, ty), label, font=font)
            draw.rectangle(tb, fill=(255, 255, 255))
            draw.text((x1, ty), label, font=font, fill=color)
        if label == "image":
            if boxes:
                p = out_dir / "images" / f"{len(crops)}.jpg"
                image.crop(boxes[0]).save(p)
                crops.append(p)
                md = md.replace(full, f"![](images/{len(crops) - 1}.jpg)\n", 1)
            else:
                md = md.replace(full, "", 1)
        else:
            md = md.replace(full, "", 1)
    md = md.replace("\\coloneqq", ":=").replace("\\eqqcolon", "=:").strip()
    canvas.paste(overlay, (0, 0), overlay)
    boxes_path = out_dir / "result_with_boxes.jpg"
    canvas.save(boxes_path, quality=90)
    (out_dir / "result.mmd").write_text(md, encoding="utf-8")
    return PageResult(md, raw, boxes_path, crops)


def parse_pages(spec, n):
    if not spec or not spec.strip():
        return list(range(n))
    out = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        lo = max(int(a) - 1, 0)
        hi = int(b) if b else lo + 1
        out.extend(range(lo, min(hi, n)))
    return out


def pdf_to_images(pdf, pages, dpi, out_dir):
    import fitz

    doc = fitz.open(pdf)
    paths = []
    for i in parse_pages(pages, doc.page_count):
        p = Path(out_dir) / f"{Path(pdf).stem}_p{i + 1:03d}.png"
        doc[i].get_pixmap(dpi=dpi).save(p)
        paths.append(p)
    return paths


class OCR:
    def __init__(self, fast=True):
        self.tok = AutoTokenizer.from_pretrained(WEIGHTS, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            WEIGHTS, _attn_implementation="eager", trust_remote_code=True, use_safetensors=True
        )
        self.model = model.eval().cuda().to(torch.bfloat16)
        if fast:
            fast_decode.install(self.model)
        gen = self.model.generate
        self._last = None

        def capture(*a, **k):
            ids = gen(*a, **k)
            prompt = a[0] if a else k["input_ids"]
            self._last = ids[0, prompt.shape[1]:].tolist()
            return ids

        self.model.generate = capture

    def run(self, image_path, out_dir, free=False):
        self._last = None
        with tempfile.TemporaryDirectory() as scratch:
            self.model.infer(
                self.tok, prompt=PROMPT_FREE if free else PROMPT_MD, image_file=str(image_path),
                output_path=scratch, base_size=1024, image_size=768, crop_mode=True,
                save_results=False,
            )
        raw = self.tok.decode(self._last)
        if raw.endswith(STOP):
            raw = raw[: -len(STOP)]
        return postprocess(raw.strip(), load_page_image(image_path), out_dir)

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
