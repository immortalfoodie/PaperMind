# Research Paper Summarizer using Transformer Models

A complete mini-project for automatic summarization of research papers using BART (Bidirectional and Auto-Regressive Transformers).

## 📋 Project Overview

This project implements an intelligent text summarization system that can:
- Extract text from PDF research papers
- Generate concise summaries using BART transformer model
- Provide multiple output formats (paragraph, bullet points, simplified)
- Allow control over summary length
- Display compression statistics

## 🎯 Features

- **PDF Support**: Upload and process research papers in PDF format
- **Text Input**: Paste text directly for quick summarization
- **Multiple Output Formats**:
  - Paragraph summary
  - Bullet point summary
  - Simplified explanation
- **Customizable Length**: Short, Medium, or Long summaries
- **User-Friendly Interface**: Built with Streamlit
- **Real-time Processing**: Instant summarization using pre-trained BART

## 🛠️ Technology Stack

- **Language**: Python 3.8+
- **Framework**: Streamlit
- **Model**: BART (facebook/bart-large-cnn)
- **Libraries**:
  - Transformers (Hugging Face)
  - PyTorch
  - PyPDF2

## 📦 Installation & Setup

### Step 1: Install Python
Make sure Python 3.8 or higher is installed on your system.

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 📖 How to Use

1. **Choose Input Method**: Select "Upload PDF" or "Paste Text"
2. **Configure Settings**: 
   - Select summary length (Short/Medium/Long)
   - Choose output formats
3. **Provide Input**: Upload PDF or paste text
4. **Generate Summary**: Click "Generate Summary" button
5. **View Results**: See paragraph summary, bullet points, and statistics

## 🎓 For Students

### Running in VS Code

1. Open project folder in VS Code
2. Open terminal (Ctrl + `)
3. Activate virtual environment:
   ```
   venv\Scripts\activate
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```

### Testing the Application

Use sample research papers from:
- arXiv.org
- Google Scholar
- IEEE Xplore

## 🔬 Model Information

**BART (Bidirectional and Auto-Regressive Transformers)**
- Developed by Facebook AI
- Pre-trained on CNN/DailyMail dataset
- Specialized for abstractive summarization
- Uses encoder-decoder architecture

## 📊 Expected Results

- Compression ratio: 70-90%
- Summary quality: High coherence and relevance
- Processing time: 5-15 seconds (depending on text length)

## 🚀 Future Enhancements

- Multi-language support
- Keyword extraction
- Citation analysis
- Summary comparison
- Export to PDF/Word

## 👨‍💻 Author

**[Your Name]**
Second Year Engineering Student
Mini Project: Transformer Models for Text Generation

## 📄 License

This project is created for educational purposes.

## 🙏 Acknowledgments

- Hugging Face for transformer models
- Facebook AI for BART
- Streamlit for the UI framework
