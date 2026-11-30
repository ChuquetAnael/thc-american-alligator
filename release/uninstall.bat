@echo off
rem American Alligator mod for theHunter Classic Reloaded - uninstaller (needs Python 3, see README.txt)
setlocal
cd /d "%~dp0"
set PYEXE=
py -3 -c "import sys" >nul 2>nul && set PYEXE=py -3
if not defined PYEXE python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul && set PYEXE=python
if not defined PYEXE (
    echo Python 3 was not found on this PC.
    echo Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^),
    echo then run uninstall.bat again.
    pause
    exit /b 1
)
if "%~1"=="" (
    %PYEXE% -B files\install.py --uninstall
) else (
    %PYEXE% -B files\install.py --uninstall --game "%~1"
)
echo.
pause
