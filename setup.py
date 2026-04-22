#!/usr/bin/env python
import subprocess
import sys
import os

# Change to project directory (auto-detect from script location)
project_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_dir)

print("Current directory:", os.getcwd())
print()

# Step 1: Create virtual environment
print("===== Step 1: Creating Python virtual environment =====")
try:
    subprocess.run([sys.executable, '-m', 'venv', 'venv'], check=True)
    print("✓ Virtual environment created successfully")
except Exception as e:
    print(f"✗ Error creating venv: {e}")
    sys.exit(1)

print()

# Step 2 & 3: Activate and install dependencies
print("===== Step 2 & 3: Activating venv and installing dependencies =====")
print("This may take 5-10 minutes on first run due to model downloads...")
print()

# Get the python executable in the venv
if sys.platform == 'win32':
    venv_python = os.path.join(project_dir, 'venv', 'Scripts', 'python.exe')
    pip_exe = os.path.join(project_dir, 'venv', 'Scripts', 'pip.exe')
else:
    venv_python = os.path.join(project_dir, 'venv', 'bin', 'python')
    pip_exe = os.path.join(project_dir, 'venv', 'bin', 'pip')

try:
    result = subprocess.run([pip_exe, 'install', '-r', 'requirements.txt'], 
                          capture_output=False, text=True)
    if result.returncode == 0:
        print("✓ Dependencies installed successfully")
    else:
        print("✗ Error installing dependencies")
        sys.exit(1)
except Exception as e:
    print(f"✗ Error: {e}")
    sys.exit(1)

print()
print("===== Step 4: Starting Streamlit app =====")
print("Opening app at: http://localhost:8501")
print()

try:
    subprocess.run([pip_exe, 'install', 'streamlit'], check=True)
    subprocess.run([venv_python, '-m', 'streamlit', 'run', 'app.py'], check=False)
except Exception as e:
    print(f"✗ Error: {e}")
    sys.exit(1)
