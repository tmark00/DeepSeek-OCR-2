**English** | [Polski](WINDOWS.pl.md)

# DeepSeek-OCR-2 on native Windows / Blackwell (sm_120)

This fork runs [DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2) natively on Windows
with RTX 50-series GPUs, without WSL, vLLM or flash-attn. On top of the original Hugging Face path
it adds:

- **CUDA Graph decoding.** About 10× faster per page, and the output is token-identical to HF
  `generate`.
- **A shared OCR core** that no longer calls `eval()` on model output.
- **A local Gradio UI** (EN/PL) and a CLI.

Reference machine: RTX 5090 Laptop (24 GB, 82 SMs), driver 621.40, torch 2.11.0+cu128,
transformers 4.46.3. Peak VRAM is 12.9 GiB.

## Why not the upstream setup

Upstream pins CUDA 11.8, torch 2.6, vLLM 0.8.5 and flash-attn 2.7.3. CUDA 11.8 cannot target
sm_120, so every kernel launch fails with `no kernel image is available`. This fork uses the HF
transformers path with torch built for CUDA 12.8.

Attention runs as `eager`. The decoder's `ATTENTION_CLASSES` offers only `eager` and
`flash_attention_2`, and there are no flash-attn wheels for Windows on sm_120. The vision
encoder already uses SDPA internally.

## Install

You need an NVIDIA driver with CUDA 12.8 support, Git and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/tmark00/DeepSeek-OCR-2.git
cd DeepSeek-OCR-2
uv venv -p 3.12 .venv
uv pip install -p .venv\Scripts\python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -p .venv\Scripts\python.exe -r requirements-windows.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('deepseek-ai/DeepSeek-OCR-2', local_dir='weights')"
```

The weights are about 6.8 GB of BF16 safetensors. The model's `trust_remote_code` modules are
loaded from `weights/`.

## Usage

### UI

```powershell
.\ui.ps1            # http://127.0.0.1:7861, bound to loopback only
```

- **Input:** images or PDFs. PDFs are rasterized with PyMuPDF at a DPI you choose and an
  optional page range such as `1-3,7`.
- **Modes:** *Markdown with layout* (the `<|grounding|>` prompt) or *Plain text* (`Free OCR.`).
- **Output:** rendered Markdown (KaTeX for `\(..\)` / `\[..\]`), the raw Markdown, layout boxes
  per page, and a zip with the combined `.md` and the cropped figures. A copy goes to
  `wyniki_ui/<timestamp>_<name>/`.
- **Model lifetime:** the model loads on the first request and stays resident. *Free GPU* drops
  it and releases the CUDA caching allocator. About 400 MiB of CUDA context remains. *Quit* frees the model and ends the server process,
  so nothing is left in RAM or VRAM; the launcher window closes with it.
- **Language:** the EN/PL switch in the top-right corner is stored in the browser's
  localStorage.

### CLI

```powershell
.\ocr.ps1 scan.png
.\ocr.ps1 doc.pdf --pages 1-3,7 --dpi 200
.\ocr.ps1 scan.jpg --free        # plain-text prompt
.\ocr.ps1 scan.jpg --hf          # original HF generate, for A/B checks
```

Each page writes `wyniki/<name>/result.mmd`, `result_with_boxes.jpg` and `images/`.

## CUDA Graph decoding (`fast_decode.py`)

**The problem.** HF `generate` is launch-bound here. Each decoded token runs about 530 Python
module calls and about 600 kernels. Each launch costs 14–23 µs under WDDM (measured with
back-to-back bf16 adds and 896×1280 GEMVs). In addition, `DeepseekV2MoE.moe_infer` calls
`tokens_per_expert.cpu()` in each of the 11 MoE layers. The result is about 60 ms per token at
about 13 tok/s, while the GPU sits in P8 at 0–11% utilization.

Removing the per-layer host sync on its own changes nothing measurable: the Python overhead
dominates. The fix is to take Python out of the decode loop.

**How the replacement works.** `model.generate` is replaced with an implementation that:

1. **Prefill.** Runs prefill (vision encoder plus prompt) through the unmodified HF
   `forward`, then copies the legacy KV tuple into a static buffer of shape
   `[12 layers, 1, 10 heads, Lmax=10240, 128]` in bf16 (about 600 MB).
2. **Decode step.** Reimplements one step against the model's own modules: embedding,
   RMSNorm, q/k/v/o projections, `rotary_emb`, the MoE gate, shared experts, the final norm and
   `lm_head`. Two pieces are new:
   - Attention writes the current K/V with `index_copy_` at a device-side position and attends
     over `K[:, :, :L]` under an additive mask (`finfo(bf16).min` above the current position).
   - Routed experts are stacked once per layer into `[64, ·, ·]` tensors. The originals become
     views, so no memory is duplicated. Experts are selected with a device-side gather on
     `topk_idx`, with no host sync.
3. **Capture.** Captures that step as a `torch.cuda.CUDAGraph` per 1024-position bucket
   (`L = ceil((pos+1)/1024)·1024`), lazily, from a shared memory pool. Each token costs one
   `replay()` plus one `.item()` on the argmax.
4. **Token selection.** Keeps greedy decoding and `no_repeat_ngram_size=20` on the host, with
   the same rule as `NoRepeatNGramLogitsProcessor`. The n-gram table is updated incrementally
   (O(1) per token) instead of being rebuilt from the whole sequence at every step. The banned
   set is applied only when the raw argmax falls into it.

**Numerics.** The step follows the HF op order and dtypes. Everything runs under the same bf16
autocast that `infer` uses, captured with `cache_enabled=False`. Softmax is computed in FP32
and cast back to bf16, and the MoE combine also runs in FP32. The only structural difference
is that attention runs over a masked, bucket-padded key range instead of the exact length.

**Verification.** Greedy output was compared against HF `generate` on four pages of the bundled
paper PDF, with dense text, formulas and a figure. All four are identical character for
character.

| Page | HF `generate` | CUDA Graph | Output |
|---|---|---|---|
| 3 | 72–132 s | 7.7 s | identical |
| 9 | 85–102 s | 8.1 s | identical |
| 6 | 21.3 s | 4.7 s | identical |
| 7 | 24.1 s | 3.8 s | identical |

HF timings vary widely between runs because the launch-bound path is sensitive to GPU power-state
transitions. The graph path is stable. A single `.\ocr.ps1` run also pays about 15 s of model
load, which the UI pays only once.

## Result saving without `eval()` (`ocr_core.py`)

Upstream `infer(save_results=True)` calls `eval()` on model output in two places:

- in `extract_coordinates_and_label`, on every `<|det|>` coordinate string;
- on the whole output, when it contains `line_type` (the geometry-plot branch).

Since the output transcribes arbitrary input documents, this is code execution driven by
document content. `ocr_core.py` calls `infer(save_results=False)`, captures the token IDs from
`generate` and does its own post-processing:

- coordinates are parsed with a numeric regex and scaled from the 0–999 grid;
- figures are cropped and the image refs are rewritten as `images/N.jpg`;
- the layout boxes are drawn.

The geometry-plot branch is not implemented. Markdown output is otherwise identical to
upstream.

## Files

| File | Role |
|---|---|
| `fast_decode.py` | Static-KV decode step, CUDA Graph capture per bucket, and the `generate` replacement. |
| `ocr_core.py` | Model loading, PDF rasterization, output capture and safe post-processing. |
| `app.py`, `ui.ps1` | Gradio UI with EN/PL strings. |
| `ocr.py`, `ocr.ps1` | CLI. |
| `requirements-windows.txt` | Dependency pins for this setup. torch is installed separately from the cu128 index. |

## Limitations

- **Output length.** `Lmax = 10240` covers prompt plus output. With a long visual prompt (up to
  about 1,120 image tokens plus text), the effective `max_new_tokens` is slightly below
  upstream's 8,192.
- **Prefill.** Prefill and the vision encoder (SAM and the Qwen2-based encoder) still run
  through HF. On short pages they now dominate wall time.
- **Batch size.** Pages are processed one at a time, with batch size 1.
- **vLLM.** The upstream vLLM scripts (`DeepSeek-OCR2-master/DeepSeek-OCR2-vllm`) are unchanged
  and are not supported on Windows.
