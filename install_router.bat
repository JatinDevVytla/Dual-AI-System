@echo off
cd /d "%~dp0"
py -m pip install -r requirements.txt || goto :fail
if not exist "%APPDATA%\DAIS" mkdir "%APPDATA%\DAIS"
copy /y models\router.joblib "%APPDATA%\DAIS\router.joblib" || goto :fail
echo Router installed.
pause
exit /b
:fail
echo Install failed. See the messages above.
pause
