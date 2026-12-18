[English](WINDOWS.md) | **Polski**

# DeepSeek-OCR-2 natywnie pod Windows / Blackwell (sm_120)

Ten fork uruchamia [DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2) natywnie pod
Windows na kartach RTX 50xx, bez WSL, vLLM i flash-attn. Do ścieżki HF transformers dokłada:

- **Dekod na grafie CUDA.** Strona idzie ok. 10× szybciej, a wyjście jest identyczne co do
  tokenu z `generate` z HF.
- **Wspólny rdzeń OCR**, który nie wywołuje `eval()` na wyjściu modelu.
- **Lokalne UI w Gradio** (EN/PL) i CLI.

Maszyna referencyjna: RTX 5090 Laptop (24 GB, 82 SM), sterownik 621.40, torch 2.11.0+cu128,
transformers 4.46.3. Szczyt VRAM wynosi 12,9 GiB.

## Dlaczego nie konfiguracja z upstreamu

Upstream przypina CUDA 11.8, torch 2.6, vLLM 0.8.5 i flash-attn 2.7.3. CUDA 11.8 nie generuje
kodu pod sm_120, więc każde uruchomienie kernela kończy się błędem
`no kernel image is available`. Tu używana jest ścieżka HF transformers z torchem zbudowanym pod
CUDA 12.8.

Atencja działa w trybie `eager`. `ATTENTION_CLASSES` dekodera oferuje tylko `eager`
i `flash_attention_2`, a kół flash-attn dla Windows na sm_120 nie ma. Enkoder wizji i tak
korzysta wewnętrznie z SDPA.

## Instalacja

Potrzebne są: sterownik NVIDIA z obsługą CUDA 12.8, Git i [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/tmark00/DeepSeek-OCR-2.git
cd DeepSeek-OCR-2
uv venv -p 3.12 .venv
uv pip install -p .venv\Scripts\python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -p .venv\Scripts\python.exe -r requirements-windows.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('deepseek-ai/DeepSeek-OCR-2', local_dir='weights')"
```

Wagi to ok. 6,8 GB safetensors w BF16. Moduły `trust_remote_code` modelu ładują się
z `weights/`.

## Użycie

### UI

```powershell
.\ui.ps1            # http://127.0.0.1:7861, nasłuch tylko na loopbacku
```

- **Wejście:** obrazy albo PDF. PDF jest rasteryzowany przez PyMuPDF z wybranym DPI
  i opcjonalnym zakresem stron, np. `1-3,7`.
- **Tryby:** *Markdown z układem* (prompt `<|grounding|>`) albo *Sam tekst* (`Free OCR.`).
- **Wyjście:** wyrenderowany Markdown (KaTeX dla `\(..\)` / `\[..\]`), surowy Markdown, ramki
  układu dla każdej strony oraz zip ze złożonym `.md` i wyciętymi rysunkami. Kopia trafia do
  `wyniki_ui/<znacznik_czasu>_<nazwa>/`.
- **Czas życia modelu:** model ładuje się przy pierwszym żądaniu i zostaje w pamięci.
  *Zwolnij GPU* usuwa go i opróżnia cache alokatora CUDA. Zostaje ok. 400 MiB kontekstu CUDA.
  *Zakończ* zwalnia model i kończy proces serwera, więc w RAM ani w VRAM nic nie zostaje;
  okno startowe zamyka się razem z nim.
- **Język:** przełącznik EN/PL w prawym górnym rogu zapamiętuje wybór w localStorage
  przeglądarki.

### CLI

```powershell
.\ocr.ps1 skan.png
.\ocr.ps1 dok.pdf --pages 1-3,7 --dpi 200
.\ocr.ps1 skan.jpg --free        # prompt na sam tekst
.\ocr.ps1 skan.jpg --hf          # oryginalny generate z HF, do porównań A/B
```

Każda strona zapisuje `wyniki/<nazwa>/result.mmd`, `result_with_boxes.jpg` i `images/`.

## Dekod na grafie CUDA (`fast_decode.py`)

**Problem.** `generate` z HF jest tu ograniczony narzutem uruchamiania kerneli. Na każdy token
przypada ok. 530 wywołań modułów Pythona i ok. 600 kerneli. Każde uruchomienie kosztuje pod
WDDM 14–23 µs (zmierzone na seriach bf16 add i GEMV 896×1280). Do tego
`DeepseekV2MoE.moe_infer` robi `tokens_per_expert.cpu()` w każdej z 11 warstw MoE. W efekcie
token zajmuje ok. 60 ms, co daje ok. 13 tok/s, a GPU stoi w P8 przy obciążeniu 0–11%.

Samo usunięcie synchronizacji z hostem w każdej warstwie nie daje mierzalnego zysku, bo
dominuje narzut Pythona. Rozwiązaniem jest wyjęcie Pythona z pętli dekodu.

**Jak działa zamiennik.** `model.generate` zastępuje implementacja, która:

1. **Prefill.** Puszcza prefill (enkoder wizji plus prompt) przez niezmieniony `forward` z HF,
   a potem kopiuje KV w formie krotek do statycznego bufora o kształcie
   `[12 warstw, 1, 10 głów, Lmax=10240, 128]` w bf16 (ok. 600 MB).
2. **Krok dekodu.** Implementuje jeden krok na modułach samego modelu: embedding, RMSNorm,
   projekcje q/k/v/o, `rotary_emb`, bramka MoE, wspólni eksperci, końcowa norma i `lm_head`.
   Nowe są dwa elementy:
   - Atencja zapisuje bieżące K/V przez `index_copy_` na pozycji trzymanej na GPU i liczy po
     `K[:, :, :L]` z addytywną maską (`finfo(bf16).min` powyżej bieżącej pozycji).
   - Eksperci routowani są raz na warstwę składani w tensory `[64, ·, ·]`. Oryginały stają się
     ich widokami, więc pamięć się nie dubluje. Ekspertów wybiera gather na GPU po
     `topk_idx`, bez synchronizacji z hostem.
3. **Nagranie.** Nagrywa ten krok jako `torch.cuda.CUDAGraph`, osobny dla każdego przedziału po
   1024 pozycje (`L = ceil((pos+1)/1024)·1024`), leniwie i ze wspólnej puli pamięci. Na token
   przypada jedno `replay()` i jedno `.item()` na argmaksie.
4. **Wybór tokenu.** Dekodowanie zachłanne i `no_repeat_ngram_size=20` zostają na hoście,
   z tą samą regułą co w `NoRepeatNGramLogitsProcessor`. Tablica n-gramów jest aktualizowana
   przyrostowo (O(1) na token), zamiast budować ją od nowa z całej sekwencji w każdym kroku.
   Zakazany zbiór jest stosowany tylko wtedy, gdy surowy argmaks do niego trafia.

**Numeryka.** Krok zachowuje kolejność operacji i typy danych z HF. Wszystko działa pod tym
samym autocastem bf16 co w `infer`, nagranym z `cache_enabled=False`. Softmax liczony jest
w FP32 i rzutowany z powrotem na bf16, a łączenie wyników ekspertów MoE też idzie w FP32.
Jedyna różnica strukturalna to atencja po zamaskowanym zakresie kluczy, dopełnionym do granicy
przedziału, zamiast po dokładnej długości.

**Weryfikacja.** Wyjście zachłanne porównałem z `generate` z HF na czterech stronach
dołączonego do repo artykułu (gęsty tekst, wzory, rysunek). Wszystkie cztery są identyczne co
do znaku.

| Strona | `generate` z HF | graf CUDA | Wyjście |
|---|---|---|---|
| 3 | 72–132 s | 7,7 s | identyczne |
| 9 | 85–102 s | 8,1 s | identyczne |
| 6 | 21,3 s | 4,7 s | identyczne |
| 7 | 24,1 s | 3,8 s | identyczne |

Czasy HF mocno się wahają, bo ścieżka ograniczona narzutem uruchamiania jest wrażliwa na
przejścia GPU między stanami zasilania. Ścieżka z grafem jest stabilna. Pojedyncze
uruchomienie `.\ocr.ps1` płaci jeszcze ok. 15 s za ładowanie modelu, a UI płaci je tylko raz.

## Zapis wyników bez `eval()` (`ocr_core.py`)

Oryginalne `infer(save_results=True)` wywołuje `eval()` na wyjściu modelu w dwóch miejscach:

- w `extract_coordinates_and_label`, na każdym napisie ze współrzędnymi `<|det|>`;
- na całym wyjściu, gdy zawiera ono `line_type` (gałąź wykresów geometrii).

Wyjście przepisuje treść dowolnego dokumentu wejściowego, więc jest to wykonywanie kodu
sterowane zawartością dokumentu. `ocr_core.py` woła `infer(save_results=False)`, przechwytuje
ID tokenów z `generate` i sam robi post-processing:

- parsuje współrzędne liczbowym wyrażeniem regularnym i skaluje je z siatki 0–999;
- wycina rysunki i przepisuje odnośniki obrazów na `images/N.jpg`;
- rysuje ramki układu.

Gałąź wykresów geometrii nie jest zaimplementowana. Poza nią Markdown jest identyczny
z upstreamem.

## Pliki

| Plik | Rola |
|---|---|
| `fast_decode.py` | Krok dekodu ze statycznym KV, nagrywanie grafu CUDA dla każdego przedziału i zamiennik `generate`. |
| `ocr_core.py` | Ładowanie modelu, rasteryzacja PDF, przechwytywanie wyjścia i bezpieczny post-processing. |
| `app.py`, `ui.ps1` | UI w Gradio z tekstami EN/PL. |
| `ocr.py`, `ocr.ps1` | CLI. |
| `requirements-windows.txt` | Przypięte zależności tej konfiguracji. torch instaluje się osobno z indeksu cu128. |

## Ograniczenia

- **Długość wyjścia.** `Lmax = 10240` obejmuje prompt i wyjście. Przy długim prompcie
  obrazowym (do ok. 1120 tokenów obrazu plus tekst) efektywne `max_new_tokens` jest trochę
  niższe niż 8192 w upstreamie.
- **Prefill.** Prefill i enkoder wizji (SAM oraz enkoder oparty na Qwen2) dalej idą przez HF.
  Przy krótkich stronach to one dominują czas.
- **Rozmiar wsadu.** Strony są przetwarzane po jednej, z wsadem 1.
- **vLLM.** Skrypty vLLM z upstreamu (`DeepSeek-OCR2-master/DeepSeek-OCR2-vllm`) są bez zmian
  i pod Windows nie działają.
