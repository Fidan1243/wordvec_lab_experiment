@echo off
setlocal

set "CONDA_ROOT=C:\ProgramData\anaconda3"

call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"
call conda activate ml
if errorlevel 1 (
    echo [ERROR] Cannot activate conda env "ml".
    pause
    exit /b 1
)

cd /d "D:\wordvec_lab"
jupyter lab

if errorlevel 1 (
    echo.
    echo [INFO] Jupyter exited with code %errorlevel%
    pause
)

endlocal