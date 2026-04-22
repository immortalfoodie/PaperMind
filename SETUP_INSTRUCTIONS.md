# Complete Setup Instructions for Research Paper Summarizer

## 🎯 For Complete Beginners

### Prerequisites
1. **Python Installation**
   - Download Python 3.8 or higher from [python.org](https://www.python.org/downloads/)
   - During installation, CHECK the box "Add Python to PATH"
   - Verify installation:
     ```
     python --version
     ```

2. **VS Code Installation**
   - Download from [code.visualstudio.com](https://code.visualstudio.com/)
   - Install Python extension in VS Code

### Step-by-Step Setup

#### Step 1: Download Project
- Extract the project folder to Desktop or Documents
- Remember the folder location

#### Step 2: Open in VS Code
1. Open VS Code
2. File → Open Folder
3. Select the project folder
4. VS Code will open the project

#### Step 3: Open Terminal
1. In VS Code, press `Ctrl + ` (Ctrl + backtick)
2. Terminal will open at the bottom
3. You should see the project path

#### Step 4: Create Virtual Environment
```bash
python -m venv venv
```
Wait for completion (30-60 seconds)

#### Step 5: Activate Virtual Environment
**On Windows:**
```bash
venv\Scripts\activate
```

You should see `(venv)` at the beginning of your terminal line.

#### Step 6: Install Dependencies
```bash
pip install -r requirements.txt
```

**IMPORTANT**: This will download ~2GB of data. Ensure:
- Stable internet connection
- Sufficient disk space (5GB free)
- Wait time: 10-20 minutes

You'll see packages being downloaded:
- streamlit
- transformers
- torch
- PyPDF2

#### Step 7: Run the Application
```bash
streamlit run app.py
```

First run will download the BART model (~1.5GB). Wait patiently.

#### Step 8: Application Opens
- Browser will automatically open
- URL: http://localhost:8501
- If not, manually open the URL shown in terminal

## 🎮 Using the Application

### Test with Sample Text

**Sample Research Abstract:**
```
Transformers have revolutionized natural language processing by introducing 
the attention mechanism, which allows models to weigh the importance of 
different words in a sentence. Unlike recurrent neural networks, transformers 
process entire sequences simultaneously, leading to better parallelization 
and improved performance. The BART model combines bidirectional encoding 
with autoregressive decoding, making it particularly effective for text 
generation tasks such as summarization. Our experiments demonstrate that 
BART achieves state-of-the-art results on benchmark datasets while 
maintaining computational efficiency.
```

### Steps to Test:
1. Select "Paste Text" in sidebar
2. Paste the sample text
3. Choose "Medium" length
4. Select all output formats
5. Click "Generate Summary"
6. View results in ~10 seconds

### Test with PDF
1. Select "Upload PDF"
2. Click "Browse files"
3. Select any research paper PDF
4. Wait for text extraction
5. Click "Generate Summary"

## 🔧 Troubleshooting

### Problem 1: "python is not recognized"
**Solution**: Python not in PATH
- Reinstall Python with "Add to PATH" checked
- OR add Python manually to environment variables

### Problem 2: Virtual environment activation fails
**Solution**: 
```bash
# Try this instead:
.\venv\Scripts\activate
```

### Problem 3: pip install fails
**Solution**:
```bash
# Update pip first:
python -m pip install --upgrade pip

# Then try again:
pip install -r requirements.txt
```

### Problem 4: Torch installation too large
**Solution**: Use CPU-only version
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Problem 5: "Module not found" error
**Solution**: Ensure virtual environment is activated
- You should see `(venv)` in terminal
- If not, run activation command again

### Problem 6: Streamlit won't start
**Solution**:
```bash
# Kill any running Streamlit:
Ctrl + C in terminal

# Clear cache and restart:
streamlit cache clear
streamlit run app.py
```

### Problem 7: Model download is stuck
**Solution**:
- Check internet connection
- Wait patiently (first download takes 10-20 mins)
- Model is cached, subsequent runs are fast

## 📱 Running for Demonstration

### Before Demonstration:
1. Test the application beforehand
2. Prepare 2-3 sample papers
3. Close unnecessary applications
4. Ensure stable internet (only for first run)

### During Demonstration:
1. Open VS Code
2. Activate virtual environment
3. Run: `streamlit run app.py`
4. Wait for browser to open
5. Demonstrate features:
   - Text input
   - PDF upload
   - Different summary lengths
   - Multiple output formats
   - Statistics display

### For Viva:
- Keep VS Code open showing code
- Keep browser with app running
- Have sample outputs ready
- Understand code structure (refer to EXPLANATION.md)

## 🎓 Directory Structure

```
research-paper-summarizer/
│
├── app.py                      # Main application
├── requirements.txt            # Dependencies
├── README.md                   # Project overview
├── SETUP_INSTRUCTIONS.md       # This file
├── EXPLANATION.md              # Technical explanations
├── VIVA_QUESTIONS.md           # Viva preparation
├── ACADEMIC_REPORT.md          # Full report
│
├── venv/                       # Virtual environment (created)
└── sample_papers/              # Test PDFs (add your own)
```

## ⚡ Quick Start (For Experienced Users)

```bash
# Clone/extract project
cd research-paper-summarizer

# Setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Run
streamlit run app.py
```

## 💾 Saving Your Work

### After Making Changes:
1. Save all files (Ctrl + S)
2. Keep virtual environment activated
3. Re-run application to see changes

### Before Submission:
1. Deactivate virtual environment: `deactivate`
2. Delete `venv` folder (to reduce size)
3. Compress project folder
4. Instructor can recreate venv using requirements.txt

## 🆘 Getting Help

If stuck:
1. Check error message in terminal
2. Refer to Troubleshooting section
3. Google the exact error message
4. Check Python and package versions
5. Ensure internet connectivity

## ✅ Verification Checklist

Before demonstration:
- [ ] Python installed and in PATH
- [ ] VS Code installed
- [ ] Project folder extracted
- [ ] Virtual environment created
- [ ] All packages installed
- [ ] BART model downloaded
- [ ] Application runs successfully
- [ ] Sample outputs tested
- [ ] Code understood (read EXPLANATION.md)
- [ ] Viva questions reviewed

## 📞 Common Commands Reference

```bash
# Activate virtual environment
venv\Scripts\activate

# Deactivate
deactivate

# Install packages
pip install -r requirements.txt

# Run application
streamlit run app.py

# Stop application
Ctrl + C

# Check Python version
python --version

# Check installed packages
pip list

# Clear Streamlit cache
streamlit cache clear
```

---

**Good luck with your project! 🎉**
