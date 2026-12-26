@echo off
cd /d "%~dp0"
py -m venv .venv || goto :fail
.venv\Scripts\pip install -r requirements.txt pyinstaller || goto :fail
.venv\Scripts\pyinstaller --noconfirm --windowed --name DAIS --add-data "static;static" --collect-all sklearn --collect-all keyring desktop.py || goto :fail
echo Done. Your app is dist\DAIS\DAIS.exe
pause
exit /b
:fail
echo Build failed. See the messages above.
pause
