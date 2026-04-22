@echo off
cd /d "%~dp0"
echo Current directory:
cd

set "VENV_DIR=.venv"

echo.
echo ===== Step 1: Creating Python virtual environment (if needed) =====
if not exist "%VENV_DIR%\Scripts\python.exe" (
	python -m venv "%VENV_DIR%"
)

echo.
echo ===== Step 2: Activating virtual environment =====
call "%VENV_DIR%\Scripts\activate.bat"

echo.
echo ===== Step 3: Installing dependencies from requirements.txt =====
echo This may take 5-10 minutes on first run due to model downloads...
echo.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo.
echo ===== Step 4: Starting Streamlit app =====
python -m streamlit run app.py

pause
