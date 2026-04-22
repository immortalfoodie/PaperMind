import subprocess
import sys
import os

# Change directory (auto-detect from script location)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(f"Working directory: {os.getcwd()}\n")

commands = [
    (f"{sys.executable} -m venv venv", "Creating Python virtual environment"),
]

print("=" * 70)
print("STREAMLIT APP SETUP SCRIPT")
print("=" * 70)
print()

# Step 1: Create venv
print("STEP 1: Creating Python virtual environment...")
print("-" * 70)
try:
    subprocess.run(f"{sys.executable} -m venv venv", shell=True, check=True, capture_output=False)
    print("✓ Virtual environment created\n")
except Exception as e:
    print(f"✗ Error: {e}\n")
    sys.exit(1)

# Step 2: Install dependencies
print("STEP 2: Installing dependencies from requirements.txt")
print("This may take 5-10 minutes on first run due to model downloads...")
print("-" * 70)
pip_path = os.path.join(os.getcwd(), 'venv', 'Scripts', 'pip.exe')
python_path = os.path.join(os.getcwd(), 'venv', 'Scripts', 'python.exe')

try:
    # Upgrade pip first
    subprocess.run(f'"{pip_path}" install --upgrade pip', shell=True, check=False)
    # Install requirements
    subprocess.run(f'"{pip_path}" install -r requirements.txt', shell=True, check=False, capture_output=False)
    print("✓ Dependencies installed\n")
except Exception as e:
    print(f"✗ Error: {e}\n")
    sys.exit(1)

# Step 3: Start Streamlit
print("STEP 3: Starting Streamlit app...")
print("-" * 70)
print("The app will open at http://localhost:8501")
print("Press Ctrl+C to stop the server")
print("-" * 70)
print()

try:
    subprocess.run(f'"{python_path}" -m streamlit run app.py', shell=True, check=False)
except KeyboardInterrupt:
    print("\n\nStreamlit app stopped")
except Exception as e:
    print(f"✗ Error: {e}")
