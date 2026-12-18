"""DeepSeek-OCR-2: local browser app (Gradio, 127.0.0.1 only).

Start: .\\ui.ps1  (or .venv\\Scripts\\python.exe app.py [--port 7861] [--no-browser])
The model loads on the first recognition and stays in GPU memory (~13 GB)
until you click "Free GPU". "Quit" frees the model and stops the server process.
The UI language (EN/PL) is chosen in the top-right
corner and remembered in the browser's localStorage; --lang sets the default.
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

T = {
    "en": {
        "title": "## DeepSeek-OCR-2 · local",
        "files": "Images or PDF",
        "mode": "Mode",
        "mode_md": "Markdown with layout",
        "mode_free": "Plain text",
        "pages": "PDF pages",
        "pages_ph": "all, or e.g. 1-3,7",
        "dpi": "PDF render DPI",
        "run": "Recognize",
        "free_gpu": "Free GPU",
        "quit": "Quit (stop server and free memory)",
        "quit_done": "Stopped: model and server removed from memory. You can close this tab.",
        "tab_preview": "Preview",
        "tab_raw": "Markdown",
        "tab_layout": "Layout",
        "gallery": "Layout boxes",
        "download": "Download (.md + figures, zip)",
        "not_loaded": "Model not loaded.",
        "loaded": "Model in GPU memory ({gib:.1f} GiB).",
        "no_files": "Add an image or a PDF.",
        "no_pages": "No pages to recognize (check the page range).",
        "loading": "Loading the model (15–20 s)…",
        "page": "Page {i}/{n}",
        "working": "Recognizing {name} ({i}/{n})…",
        "done": "Done: {n} page(s) in {t:.1f} s. Saved to {job}. {gpu}",
    },
    "pl": {
        "title": "## DeepSeek-OCR-2 · lokalnie",
        "files": "Obrazy albo PDF",
        "mode": "Tryb",
        "mode_md": "Markdown z układem",
        "mode_free": "Sam tekst",
        "pages": "Strony PDF",
        "pages_ph": "wszystkie, albo np. 1-3,7",
        "dpi": "DPI renderu PDF",
        "run": "Rozpoznaj",
        "free_gpu": "Zwolnij GPU",
        "quit": "Zakończ (wyłącz serwer i zwolnij pamięć)",
        "quit_done": "Zakończono: model i serwer usunięte z pamięci. Możesz zamknąć tę kartę.",
        "tab_preview": "Podgląd",
        "tab_raw": "Markdown",
        "tab_layout": "Układ",
        "gallery": "Ramki układu",
        "download": "Pobierz (.md + rysunki, zip)",
        "not_loaded": "Model nie jest załadowany.",
        "loaded": "Model w pamięci GPU ({gib:.1f} GiB).",
        "no_files": "Dodaj obraz albo PDF.",
        "no_pages": "Nie znalazłem stron do rozpoznania (sprawdź zakres stron).",
        "loading": "Ładuję model (15–20 s)…",
        "page": "Strona {i}/{n}",
        "working": "Rozpoznaję {name} ({i}/{n})…",
        "done": "Gotowe: {n} str. w {t:.1f} s. Zapisano w {job}. {gpu}",
    },
}
LANGS = [("English", "en"), ("Polski", "pl")]
DEFAULT_LANG = "en"

_lock = threading.Lock()
_ocr = None


def tr(lang):
    return T.get(lang, T[DEFAULT_LANG])


def get_ocr():
    global _ocr
    if _ocr is None:
        _ocr = OCR(fast=True)
    return _ocr


def gpu_status(lang):
    if _ocr is None:
        return tr(lang)["not_loaded"]
    return tr(lang)["loaded"].format(gib=torch.cuda.memory_allocated() / 2**30)


def unload(lang):
    global _ocr
    with _lock:
        if _ocr is not None:
            _ocr.close()
            _ocr = None
    return gpu_status(lang)


def quit_app(lang):
    """Free the model, then end the process shortly after this reply reaches the browser.

    Waits for a running recognition (the lock) so its files are written completely.
    os._exit skips Gradio's non-daemon server threads, which would otherwise keep the
    process alive; the OS releases the CUDA context and all host memory with it.
    """
    unload(lang)
    print("Quit requested from the UI; exiting.", flush=True)
    threading.Timer(1.0, os._exit, (0,)).start()
    return tr(lang)["quit_done"]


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


def recognize(files, mode, pages, dpi, lang, progress=gr.Progress()):
    t = tr(lang)
    free = mode == "free"
    if not files:
        yield "", "", [], None, t["no_files"]
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = Path(files[0]).stem if len(files) == 1 else f"{len(files)}-files"
    job = OUT_ROOT / f"{stamp}_{name}"
    job.mkdir(parents=True, exist_ok=True)
    preview, combined, gallery = [], [], []
    with _lock, tempfile.TemporaryDirectory() as tmp:
        imgs = collect_pages(files, pages, int(dpi), tmp)
        if not imgs:
            yield "", "", [], None, t["no_pages"]
            return
        if _ocr is None:
            yield "", "", [], None, t["loading"]
        ocr = get_ocr()
        t_all = time.perf_counter()
        for i, img in enumerate(imgs):
            progress((i, len(imgs)), desc=t["page"].format(i=i + 1, n=len(imgs)))
            yield ("\n\n---\n\n".join(preview), "\n\n".join(combined), gallery, None,
                   t["working"].format(name=img.name, i=i + 1, n=len(imgs)))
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
           t["done"].format(n=len(imgs), t=total, job=job, gpu=gpu_status(lang)))


def build(default_lang):
    t = tr(default_lang)
    with gr.Blocks(title="DeepSeek-OCR-2") as ui:
        stored = gr.BrowserState(default_lang, storage_key="deepseek-ocr2-lang")
        with gr.Row(equal_height=True):
            title = gr.Markdown(t["title"])
            lang = gr.Radio(LANGS, value=default_lang, show_label=False, container=False,
                            scale=0, min_width=220)
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                files = gr.File(label=t["files"], file_count="multiple",
                                file_types=[".pdf", *sorted(IMAGE_EXT)])
                mode = gr.Radio([(t["mode_md"], "md"), (t["mode_free"], "free")], value="md",
                                label=t["mode"])
                pages = gr.Textbox(label=t["pages"], placeholder=t["pages_ph"])
                dpi = gr.Slider(120, 300, value=200, step=10, label=t["dpi"])
                run = gr.Button(t["run"], variant="primary")
                status = gr.Markdown(gpu_status(default_lang))
                free_btn = gr.Button(t["free_gpu"])
                quit_btn = gr.Button(t["quit"], variant="stop")
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab(t["tab_preview"]) as tab_preview:
                        preview = gr.Markdown(latex_delimiters=LATEX, sanitize_html=True,
                                              height=720)
                    with gr.Tab(t["tab_raw"]) as tab_raw:
                        raw = gr.Textbox(label="Markdown", lines=30, max_lines=60,
                                         buttons=["copy"])
                    with gr.Tab(t["tab_layout"]) as tab_layout:
                        gallery = gr.Gallery(label=t["gallery"], columns=2, height=720)
                download = gr.File(label=t["download"])

        relabeled = [lang, title, files, mode, pages, dpi, run, status, free_btn, quit_btn,
                     tab_preview, tab_raw, tab_layout, gallery, download]

        def apply_lang(code, current_mode=None):
            code = code if code in T else default_lang
            t = tr(code)
            return [
                gr.Radio(value=code),
                gr.Markdown(t["title"]),
                gr.File(label=t["files"]),
                gr.Radio(choices=[(t["mode_md"], "md"), (t["mode_free"], "free")],
                         value=current_mode or "md", label=t["mode"]),
                gr.Textbox(label=t["pages"], placeholder=t["pages_ph"]),
                gr.Slider(label=t["dpi"]),
                gr.Button(t["run"]),
                gr.Markdown(gpu_status(code)),
                gr.Button(t["free_gpu"]),
                gr.Button(t["quit"]),
                gr.Tab(label=t["tab_preview"]),
                gr.Tab(label=t["tab_raw"]),
                gr.Tab(label=t["tab_layout"]),
                gr.Gallery(label=t["gallery"]),
                gr.File(label=t["download"]),
            ]

        ui.load(apply_lang, [stored], relabeled)
        lang.input(lambda code, m: [*apply_lang(code, m), code], [lang, mode],
                   [*relabeled, stored])
        run.click(recognize, [files, mode, pages, dpi, lang],
                  [preview, raw, gallery, download, status])
        free_btn.click(unload, lang, status)
        quit_btn.click(quit_app, lang, status)
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--lang", choices=sorted(T), default=DEFAULT_LANG,
                    help="default UI language before the browser stores a choice")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    OUT_ROOT.mkdir(exist_ok=True)
    build(args.lang).queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser,
        allowed_paths=[str(OUT_ROOT)],
    )


if __name__ == "__main__":
    main()
