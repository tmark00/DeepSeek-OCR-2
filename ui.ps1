# DeepSeek-OCR-2 browser app: opens http://127.0.0.1:7861.
# The model loads on the first recognition (~13 GB VRAM); "Zwolnij GPU" (Free GPU) releases it.
# "Quit" (Zakończ) in the UI stops the app and closes this window; closing the window works too.
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$host.UI.RawUI.WindowTitle = 'DeepSeek-OCR-2 UI'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\app.py" @args
