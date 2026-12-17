# DeepSeek-OCR-2: .\ocr.ps1 skan.png   |   .\ocr.ps1 dok.pdf --pages 1-3   |   --free (sam tekst)
$env:PYTHONIOENCODING = 'utf-8'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\ocr.py" @args
