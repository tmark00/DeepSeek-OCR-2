# DeepSeek-OCR-2 natywnie pod Windows na RTX 50xx (Blackwell)

Fork [deepseek-ai/DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2) uruchamiany
natywnie pod Windows, bez WSL, vLLM i flash-attn. Do tego szybki dekod nagrany jako graf CUDA,
lokalne UI w przeglądarce i CLI. Sprawdzone na RTX 5090 Laptop (24 GB, sm_120): 4–10 s na gęstą
stronę A4, ok. 13 GB VRAM.

Stos z oryginalnego README (CUDA 11.8, torch 2.6, vLLM 0.8.5, flash-attn 2.7.3) nie ma kodu
pod sm_120. Tutaj działa torch 2.11 z CUDA 12.8, transformers 4.46.3 i atencja `eager`.

## Instalacja

Potrzebne: [uv](https://docs.astral.sh/uv/), sterownik NVIDIA z obsługą CUDA 12.8.

```powershell
git clone https://github.com/tmark00/DeepSeek-OCR-2.git
cd DeepSeek-OCR-2
uv venv -p 3.12 .venv
uv pip install -p .venv\Scripts\python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -p .venv\Scripts\python.exe -r requirements-windows.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('deepseek-ai/DeepSeek-OCR-2', local_dir='weights')"
```

## Użycie

UI w przeglądarce (`http://127.0.0.1:7861`, tylko lokalnie):

```powershell
.\ui.ps1
```

Przeciągasz obrazy albo PDF, wybierasz strony i tryb („Markdown z układem” albo „Sam tekst”).
Dostajesz podgląd ze wzorami i rysunkami, surowy markdown, strony z ramkami układu i zip
z plikiem `.md`. Model ładuje się przy pierwszym rozpoznaniu i zostaje w pamięci GPU, dopóki
nie klikniesz „Zwolnij GPU”. Wyniki trafiają do `wyniki_ui\`.

CLI:

```powershell
.\ocr.ps1 skan.png
.\ocr.ps1 dokument.pdf --pages 1-3,7 --dpi 200
.\ocr.ps1 skan.jpg --free        # sam tekst, bez układu
.\ocr.ps1 skan.jpg --hf          # oryginalny generate z HF (wolny, do porównań)
```

Wyniki trafiają do `wyniki\<nazwa>\`: `result.mmd`, `result_with_boxes.jpg` i `images\`.

## Co zmienione względem upstreamu

| Plik | Co robi |
|---|---|
| `fast_decode.py` | Podmienia `model.generate`. Prefill (obraz + prompt) idzie bez zmian przez HF, KV trafia do statycznego bufora, a jeden krok dekodu (12 warstw: atencja, MoE top-6 z 64 ekspertów, lm_head) jest nagrany jako graf CUDA, osobny dla każdego przedziału po 1024 pozycje. Wybór zachłanny i `no_repeat_ngram_size=20` działają jak w HF, ale ze słownikiem n-gramów aktualizowanym przyrostowo. |
| `ocr_core.py` | Wspólny rdzeń CLI i UI: ładowanie modelu, render PDF, zapis wyników. |
| `app.py`, `ui.ps1` | UI w Gradio. |
| `ocr.py`, `ocr.ps1` | CLI. |

**Dlaczego graf CUDA.** `generate` z HF wywołuje na każdy token ok. 530 modułów Pythona, a
uruchomienie kernela kosztuje pod Windows 14–23 µs. GPU przez większość czasu stoi
w P8, a dekod idzie z prędkością ok. 13 tok/s. W grafie kernel kosztuje ok. 0,8 µs.

| Strona (artykuł z repo) | HF `generate` | graf CUDA | wyjście |
|---|---|---|---|
| 3 | 72–132 s | 7,7 s | identyczne co do znaku |
| 9 | 85–102 s | 8,1 s | identyczne |
| 6 | 21,3 s | 4,7 s | identyczne |
| 7 | 24,1 s | 3,8 s | identyczne |

**Bezpieczeństwo.** Oryginalne `infer(save_results=True)` wywołuje `eval()` na tekście
wygenerowanym przez model: na współrzędnych ramek zawsze, a na całym wyjściu, gdy pojawi się
w nim `line_type`. `ocr_core.py` zapisuje wyniki sam. Współrzędne czyta wyrażenie regularne,
a gałąź rysującą wykresy geometrii (`line_type`) pomija.

## Ograniczenia

- Bufor KV mieści 10 240 pozycji, więc przy długim prompcie obrazowym limit nowych tokenów
  jest trochę niższy niż 8192 w oryginale.
- Prefill i enkoder wizji idą dalej ścieżką HF. Przy krótkich stronach to one dominują czas.
- Zmiany dotyczą ścieżki transformers. Katalog `DeepSeek-OCR2-master/DeepSeek-OCR2-vllm` jest
  bez zmian i pod Windows nie działa.
