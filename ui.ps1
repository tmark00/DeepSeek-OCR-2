# DeepSeek-OCR-2 UI: otwiera http://127.0.0.1:7861 w przegladarce.
# Model laduje sie przy pierwszym rozpoznaniu (~13 GB VRAM); "Zwolnij GPU" go oddaje.
# Zamkniecie tego okna zatrzymuje UI.
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$host.UI.RawUI.WindowTitle = 'DeepSeek-OCR-2 UI'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\app.py" @args
