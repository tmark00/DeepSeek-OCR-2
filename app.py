"""DeepSeek-OCR-2: local browser app (Gradio, 127.0.0.1 only).

Start: .\\ui.ps1  (or .venv\\Scripts\\python.exe app.py [--port 7861] [--no-browser])
The model loads on the first recognition and stays in GPU memory (~13 GB)
until you click "Zwolnij GPU" (Free GPU). UI labels are in Polish; see
WINDOWS.md for translations.
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse
import base64
import re
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import torch

from ocr_core import HERE, OCR, pdf_to_images

OUT_ROOT = HERE / "wyniki_ui"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
LATEX = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "\\[", "right": "\\]", "display": True},
    {"left": "\\(", "right": "\\)", "display": False},
]
IMG_REF = re.compile(r"!\[\]\(images/(\d+)\.jpg\)")

_lock = threading.Lock()
_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        _ocr = OCR(fast=True)
    return _ocr


def gpu_status():
    if _ocr is None:
        return "Model nie jest załadowany."
    used = torch.cuda.memory_allocated() / 2**30
    return f"Model w pamięci GPU ({used:.1f} GiB)."


def unload():
    global _ocr
    with _lock:
        if _ocr is not None:
            _ocr.close()
            _ocr = None
    return gpu_status()


def inline_images(md, page_dir):
    def sub(m):
        p = page_dir / "images" / f"{m.group(1)}.jpg"
        if not p.exists():
            return ""
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f"![](data:image/jpeg;base64,{b64})"

    return IMG_REF.sub(sub, md)


def collect_pages(files, pages, dpi, tmp):
    out = []
    for f in files or []:
        p = Path(f)
        if p.suffix.lower() == ".pdf":
            out += pdf_to_images(p, pages, dpi, tmp)
        elif p.suffix.lower() in IMAGE_EXT:
            dst = Path(tmp) / p.name
            shutil.copy(p, dst)
            out.append(dst)
    return out


def recognize(files, mode, pages, dpi, progress=gr.Progress()):
    free = mode == "Sam tekst"
    if not files:
        yield "", "", [], None, "Dodaj obraz albo PDF."
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = Path(files[0]).stem if len(files) == 1 else f"{len(files)}-plikow"
    job = OUT_ROOT / f"{stamp}_{name}"
    job.mkdir(parents=True, exist_ok=True)
    preview, combined, gallery = [], [], []
    with _lock, tempfile.TemporaryDirectory() as tmp:
        imgs = collect_pages(files, pages, int(dpi), tmp)
        if not imgs:
            yield "", "", [], None, "Nie znalazłem stron do rozpoznania (sprawdź zakres stron)."
            return
        if _ocr is None:
            yield "", "", [], None, "Ładuję model (kilkanaście sekund)…"
        ocr = get_ocr()
        t_all = time.perf_counter()
        for i, img in enumerate(imgs):
            progress((i, len(imgs)), desc=f"Strona {i + 1}/{len(imgs)}")
            yield ("\n\n---\n\n".join(preview), "\n\n".join(combined), gallery, None,
                   f"Rozpoznaję {img.name} ({i + 1}/{len(imgs)})…")
            page_dir = job / img.stem
            t0 = time.perf_counter()
            res = ocr.run(img, page_dir, free=free)
            dt = time.perf_counter() - t0
            header = f"<!-- {img.stem} -->" if len(imgs) > 1 else ""
            body = IMG_REF.sub(lambda m: f"![]({img.stem}/images/{m.group(1)}.jpg)", res.markdown)
            combined.append(f"{header}\n{body}".strip())
            preview.append(inline_images(res.markdown, page_dir))
            gallery.append((str(res.boxes), f"{img.stem} · {dt:.1f} s"))
        doc = job / f"{name}.md"
        doc.write_text("\n\n".join(combined) + "\n", encoding="utf-8")
        archive = shutil.make_archive(str(job), "zip", job)
        total = time.perf_counter() - t_all
    yield ("\n\n---\n\n".join(preview), "\n\n".join(combined), gallery, archive,
           f"Gotowe: {len(imgs)} str. w {total:.1f} s. Zapisano w {job}. {gpu_status()}")


def build():
    with gr.Blocks(title="DeepSeek-OCR-2") as ui:
        gr.Markdown("## DeepSeek-OCR-2 · lokalnie")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                files = gr.File(label="Obrazy albo PDF", file_count="multiple",
                                file_types=[".pdf", *sorted(IMAGE_EXT)])
                mode = gr.Radio(["Markdown z układem", "Sam tekst"], value="Markdown z układem",
                                label="Tryb")
                pages = gr.Textbox(label="Strony PDF", placeholder="wszystkie, albo np. 1-3,7")
                dpi = gr.Slider(120, 300, value=200, step=10, label="DPI renderu PDF")
                run = gr.Button("Rozpoznaj", variant="primary")
                status = gr.Markdown(gpu_status())
                free_btn = gr.Button("Zwolnij GPU")
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Podgląd"):
                        preview = gr.Markdown(latex_delimiters=LATEX, sanitize_html=True,
                                              height=720)
                    with gr.Tab("Markdown"):
                        raw = gr.Textbox(label="Markdown", lines=30, max_lines=60,
                                         buttons=["copy"])
                    with gr.Tab("Układ"):
                        gallery = gr.Gallery(label="Ramki układu", columns=2, height=720)
                download = gr.File(label="Pobierz (.md + rysunki, zip)")
        run.click(recognize, [files, mode, pages, dpi], [preview, raw, gallery, download, status])
        free_btn.click(unload, None, status)
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    OUT_ROOT.mkdir(exist_ok=True)
    build().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser,
        allowed_paths=[str(OUT_ROOT)],
    )


if __name__ == "__main__":
    main()
