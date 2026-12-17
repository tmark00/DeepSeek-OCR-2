# DeepSeek-OCR-2 on Windows with an RTX 50-series GPU

This fork lets you run [DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2) on your
own Windows PC with a recent NVIDIA card (RTX 50-series, "Blackwell"). You give it a scanned
page, a photo of a document or a PDF, and it gives you back the text as Markdown, with tables,
formulas and figures included.

You don't need WSL, Docker, vLLM or flash-attn. Everything runs locally and nothing is uploaded
anywhere.

**What this fork adds:**

- **It works on RTX 50-series cards.** The original instructions use CUDA 11.8, which can't
  run on these GPUs at all.
- **It's about 10× faster.** A dense A4 page takes 4–10 seconds instead of 1–2 minutes, and
  the text you get is identical.
- **A simple app in your browser.** Drag in a file, click a button, read or download the
  result.
- **A command-line tool** if you prefer scripts.

Tested on an RTX 5090 Laptop GPU (24 GB). The model needs about 13 GB of GPU memory, so a card
with 16 GB or more should work.

## Install

You need an up-to-date NVIDIA driver (one that supports CUDA 12.8), Git and
[uv](https://docs.astral.sh/uv/), a fast Python package manager. Open PowerShell and run:

```powershell
git clone https://github.com/tmark00/DeepSeek-OCR-2.git
cd DeepSeek-OCR-2

# Python environment
uv venv -p 3.12 .venv

# PyTorch with RTX 50-series support
uv pip install -p .venv\Scripts\python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# Everything else
uv pip install -p .venv\Scripts\python.exe -r requirements-windows.txt

# Model weights (about 7 GB, downloaded once from Hugging Face)
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('deepseek-ai/DeepSeek-OCR-2', local_dir='weights')"
```

## Use the app

```powershell
.\ui.ps1
```

Your browser opens at `http://127.0.0.1:7861`. The app is only reachable from your own computer.

1. Drag in one or more images or PDFs. For a PDF you can pick pages, for example `1-3,7`.
2. Choose a mode:
   - **Markdown z układem** ("Markdown with layout") keeps headings, tables, formulas and
     figures.
   - **Sam tekst** ("Plain text") gives just the text.
3. Click **Rozpoznaj** ("Recognize").

You get four views of the result:

- a **preview** with formulas and figures rendered;
- the **raw Markdown**, ready to copy;
- each page with **coloured boxes** showing what the model detected: titles, paragraphs,
  tables and images;
- a **zip download** with the `.md` file and the cropped figures.

The first run loads the model, which takes 15–20 seconds. After that the model stays in GPU
memory, so later pages start right away. Click **Zwolnij GPU** ("Free GPU") when you need the
memory back for something else. Results are also saved to the `wyniki_ui\` folder.

The app's buttons are labelled in Polish. The English translations are given above.

## Use the command line

```powershell
.\ocr.ps1 scan.png                            # one image
.\ocr.ps1 document.pdf --pages 1-3,7          # selected PDF pages
.\ocr.ps1 scan.jpg --free                     # plain text, no layout
```

Each page gets a folder in `wyniki\` with `result.mmd` (the Markdown),
`result_with_boxes.jpg` and an `images\` folder of cropped figures.

## Why it's faster

To write each word of the output, the model runs a few hundred small steps on the GPU. The
original code sends those steps to the GPU one at a time from Python. On Windows each hand-off
costs about 15–25 microseconds, which is much longer than the GPU needs to do the step. So the
GPU spends most of its time waiting for the next step, and you get about 13 words per second.

This fork records all those steps once as a **CUDA Graph**, a ready-made list the GPU can
replay with a single command. The maths is the same and runs in the same order, so the
output is the same. The Python overhead is gone.

| Test page (from the DeepSeek paper) | Original | This fork | Same output? |
|---|---|---|---|
| page 3 | 72–132 s | 7.7 s | yes, character for character |
| page 9 | 85–102 s | 8.1 s | yes |
| page 6 | 21.3 s | 4.7 s | yes |
| page 7 | 24.1 s | 3.8 s | yes |

The original timings vary a lot from run to run. The fork's timings stay steady.

## A safety fix

When the original code saves results, it runs part of the model's output as Python code
(`eval()`). The coordinates of every detected box always go through it, and under some
conditions the whole output does. Since the output comes from whatever document you feed in,
a crafted document could make it run arbitrary code. This fork reads the box coordinates with a
plain text pattern and never executes the output. The only feature dropped is a rarely used
geometry-diagram renderer.

## What changed in the code

| File | What it does |
|---|---|
| `fast_decode.py` | The CUDA Graph text generator that replaces the slow original. |
| `ocr_core.py` | Shared code for loading the model, turning PDFs into images and saving results safely. |
| `app.py`, `ui.ps1` | The browser app, built with [Gradio](https://www.gradio.app/). |
| `ocr.py`, `ocr.ps1` | The command-line tool. |
| `requirements-windows.txt` | Python packages for this setup. |

For the technically curious: reading the image and the prompt still uses the original Hugging
Face code. The model's memory of earlier text (the key-value cache) is copied into a
fixed-size buffer. Then one decoding step, covering 12 layers of attention and a mixture of
experts that picks 6 of 64, is captured as a CUDA Graph for each 1024-token range. Greedy
decoding and the `no_repeat_ngram_size=20` rule work exactly as in Hugging Face, but the rule
is tracked incrementally instead of being recomputed from scratch at every step.

## Limitations

- **Very long pages.** The fixed-size buffer holds 10,240 tokens in total. On a page with a
  large image prompt, the maximum output is therefore a little below the original 8,192
  tokens. Normal pages are nowhere near this.
- **Short pages.** On short pages most of the time now goes into reading the image, which this
  fork doesn't speed up.
- **vLLM.** Only the Hugging Face path was changed. The original vLLM scripts in
  `DeepSeek-OCR2-master/DeepSeek-OCR2-vllm` are untouched and don't run on Windows.
