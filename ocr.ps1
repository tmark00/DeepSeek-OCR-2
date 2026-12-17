# DeepSeek-OCR-2 CLI: .\ocr.ps1 scan.png | .\ocr.ps1 doc.pdf --pages 1-3 | --free (plain text)
$env:PYTHONIOENCODING = 'utf-8'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\ocr.py" @args
