#!/bin/bash
cd "C:\Users\Yash Naik\OneDrive\Desktop\genaiminiproject"

echo "========================================"
echo "Setting up Streamlit Research Paper Summarizer"
echo "========================================"
echo ""

echo "Step 1: Creating Python virtual environment..."
python -m venv venv
echo "✓ Virtual environment created"
echo ""

echo "Step 2: Activating virtual environment and installing dependencies..."
echo "This will take 5-10 minutes on first run due to model downloads..."
echo ""

# Determine correct paths for Windows
if [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
    PIP="./venv/Scripts/pip"
    PYTHON="./venv/Scripts/python"
else
    PIP="./venv/bin/pip"
    PYTHON="./venv/bin/python"
fi

$PIP install --upgrade pip
$PIP install -r requirements.txt

echo ""
echo "✓ Dependencies installed successfully"
echo ""

echo "Step 3: Starting Streamlit app..."
echo "App will be available at: http://localhost:8501"
echo ""

$PYTHON -m streamlit run app.py
