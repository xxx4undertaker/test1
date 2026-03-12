@echo off
cd /d "%~dp0"

echo Checking Python 3.13 and dependencies...
echo.

py -c "import easyocr; print('EasyOCR:', easyocr.__version__)"
py -c "from PIL import ImageGrab; print('PIL OK')"
py -c "import keyboard; print('keyboard OK')"

echo.
echo All checks passed! Running translator...
echo.

py screen_translator.py

pause
