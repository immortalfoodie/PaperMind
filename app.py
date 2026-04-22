"""
Research Paper Summarizer using Transformer Models
A Streamlit-based application for summarizing research papers using BART

This project demonstrates the use of Transformer architecture for text generation,
specifically using BART (Bidirectional and Auto-Regressive Transformers) for
abstractive text summarization.

Author: Yash Naik
Course: Second Year Engineering - Mini Project
Topic: Transformer Models for Text Generation
"""

import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
import PyPDF2
import torch
import re
import time
import math
import hashlib
from html import escape
from collections import Counter
from io import BytesIO
from typing import Optional, List, Tuple

import nltk
from active_learning import ActiveLearningManager
from podcast_generator import generate_podcast_script, generate_podcast_audio
from rake_nltk import Rake
from fpdf import FPDF

# Quietly download necessary NLTK data if missing
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

# Constants for model configuration
MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 1024
MIN_INPUT_LENGTH = 100
CHUNK_OVERLAP = 50  # Token overlap between chunks for context continuity
MAX_BULLETS = 14

GENERATION_PRESETS = {
    "Fast": {
        "num_beams": 1,
        "length_penalty": 1.6,
        "early_stopping": True,
        "use_second_pass": False,
        "chunk_overlap": 20,
        "max_chunks": 6,
    },
    "Balanced": {
        "num_beams": 3,
        "length_penalty": 2.0,
        "early_stopping": True,
        "use_second_pass": True,
        "chunk_overlap": 35,
        "max_chunks": 10,
    },
    "Quality": {
        "num_beams": 5,
        "length_penalty": 2.0,
        "early_stopping": False,
        "use_second_pass": True,
        "chunk_overlap": 50,
        "max_chunks": 16,
    },
}

# Summary length configurations (min_tokens, max_tokens)
LENGTH_CONFIG = {
    "Short": (30, 80),
    "Medium": (80, 150),
    "Long": (150, 300)
}

QA_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "within", "paper", "study", "research"
}

QA_DEFINITION_CUES = (
    " is ", " are ", " refers to ", " means ", " can be defined as ", " is defined as ", " known as ",
    " involves ", " process of ", " technique "
)

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PaperMind — AI Research Summarizer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# GLOBAL CSS — dark glassmorphism theme
# ─────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">

<style>
/* ── Root Variables ─────────────────────────────── */
:root {
    --bg-deep:       #050d14;
    --bg-card:       rgba(6, 25, 38, 0.76);
    --bg-card2:      rgba(8, 31, 48, 0.72);
    --border:        rgba(52, 184, 255, 0.20);
    --border-glow:   rgba(21, 201, 192, 0.52);
    --accent1:       #15c9c0;
    --accent2:       #34b8ff;
    --accent3:       #f2c14e;
    --text-primary:  #e5f3ff;
    --text-muted:    #86a9c4;
    --success:       #3ddc97;
    --warning:       #f2c14e;
  --danger:        #ef4444;
  --radius:        14px;
    --font:          'Sora', sans-serif;
    --mono:          'IBM Plex Mono', monospace;
}

/* ── Global Reset ───────────────────────────────── */
html, body, [class*="css"] {
  font-family: var(--font) !important;
  background-color: var(--bg-deep) !important;
  color: var(--text-primary) !important;
}

/* Remove default Streamlit white background */
.stApp {
    background:
        radial-gradient(circle at 12% 14%, rgba(21,201,192,0.18), transparent 42%),
        radial-gradient(circle at 88% 8%, rgba(52,184,255,0.16), transparent 36%),
        radial-gradient(circle at 76% 84%, rgba(242,193,78,0.10), transparent 32%),
        linear-gradient(145deg, #030a12 0%, #08131d 48%, #03101a 100%) !important;
  background-attachment: fixed !important;
}

/* Animated scan-grid ambience */
.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  background-image:
        linear-gradient(rgba(52,184,255,0.08) 1px, transparent 1px),
        linear-gradient(90deg, rgba(52,184,255,0.08) 1px, transparent 1px),
        radial-gradient(2px 2px at 18% 24%, rgba(21,201,192,0.28) 0%, transparent 100%),
        radial-gradient(2px 2px at 74% 40%, rgba(52,184,255,0.24) 0%, transparent 100%),
        radial-gradient(2px 2px at 42% 78%, rgba(242,193,78,0.18) 0%, transparent 100%);
    background-size: 54px 54px, 54px 54px, 340px 340px, 390px 390px, 430px 430px;
    opacity: 0.34;
    animation: driftGrid 30s linear infinite;
    z-index: 0;
    pointer-events: none;
}

.stApp::after {
    content: "";
    position: fixed;
    inset: -20% -10% auto -10%;
    height: 46vh;
    background: radial-gradient(ellipse at center, rgba(52,184,255,0.12) 0%, rgba(3,10,18,0) 72%);
    z-index: 0;
  pointer-events: none;
}

@keyframes driftGrid {
    from { transform: translate3d(0, 0, 0); }
    to { transform: translate3d(-54px, -54px, 0); }
}

@keyframes cardRise {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Main container width */
.main .block-container {
    max-width: 1180px;
    padding-top: 1.35rem;
  padding-bottom: 3rem;
    position: relative;
    z-index: 1;
    animation: cardRise 0.55s ease-out;
}

/* ── Sidebar ─────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(4,16,27,0.97) 0%, rgba(7,24,38,0.97) 100%) !important;
  border-right: 1px solid var(--border) !important;
  backdrop-filter: blur(12px);
}
[data-testid="stSidebar"] .stMarkdown h3 {
  color: var(--accent1) !important;
  font-weight: 700;
  letter-spacing: 0.02em;
}
[data-testid="stSidebar"] label {
  color: var(--text-muted) !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  letter-spacing: 0.04em !important;
  text-transform: uppercase !important;
}

/* ── Headings ─────────────────────────────────────── */
h1.hero-title {
    font-size: 2.65rem;
  font-weight: 800;
    background: linear-gradient(125deg, #e8fcff 0%, #85e8ff 36%, #31ccff 70%, #f2c14e 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  letter-spacing: -0.02em;
  line-height: 1.15;
    margin: 0.2rem 0 0.45rem;
}

.hero-shell {
    background: linear-gradient(140deg, rgba(6,31,45,0.76) 0%, rgba(5,23,35,0.70) 54%, rgba(7,32,49,0.78) 100%);
    border: 1px solid var(--border);
    border-radius: calc(var(--radius) + 2px);
    padding: 1.15rem 1.35rem 1.2rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 18px 42px rgba(0,0,0,0.34), inset 0 1px 0 rgba(255,255,255,0.03);
}

.hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    color: #9de7ff;
    border: 1px solid rgba(52,184,255,0.32);
    background: rgba(9,36,53,0.66);
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.71rem;
    font-weight: 600;
}

.hero-subtitle {
    color: var(--text-muted);
    font-size: 1rem;
    line-height: 1.72;
    margin: 0.25rem 0 0;
}

.signal-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.95rem;
}

.signal-pill {
    border: 1px solid rgba(52,184,255,0.32);
    background: linear-gradient(140deg, rgba(9,39,57,0.78), rgba(10,28,41,0.78));
    color: #a4defc;
    padding: 0.27rem 0.78rem;
    border-radius: 999px;
    font-size: 0.74rem;
    letter-spacing: 0.04em;
    font-weight: 500;
}

.workflow-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.62rem;
    margin: 0.75rem 0 1.15rem;
}

.workflow-step {
    background: rgba(8, 27, 41, 0.74);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.7rem 0.8rem;
}

.step-index {
    color: var(--accent3);
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 700;
}

.step-title {
    color: #dff6ff;
    font-size: 0.88rem;
    font-weight: 600;
    margin-top: 0.18rem;
}

.step-sub {
    color: var(--text-muted);
    font-size: 0.77rem;
    margin-top: 0.18rem;
    line-height: 1.45;
}

h2, h3 { color: var(--text-primary) !important; }

/* Section headers */
.section-header {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--text-primary);
  margin: 1.4rem 0 0.7rem;
  letter-spacing: 0.01em;
}
.section-header::after {
  content: "";
  flex: 1;
  height: 1px;
  background: linear-gradient(90deg, var(--border-glow), transparent);
  margin-left: 0.5rem;
}

/* ── Glass Cards ──────────────────────────────────── */
.glass-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.4rem 1.6rem;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 4px 30px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.04);
  margin-bottom: 1rem;
  transition: border-color 0.25s ease, box-shadow 0.25s ease;
}
.glass-card:hover {
  border-color: var(--border-glow);
    box-shadow: 0 8px 40px rgba(21,201,192,0.15), inset 0 1px 0 rgba(255,255,255,0.06);
}

/* ── Metric Cards ─────────────────────────────────── */
.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.8rem;
  margin: 0.8rem 0;
}
.metric-card {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem 1.2rem;
  text-align: center;
  transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover { transform: translateY(-2px); border-color: var(--border-glow); }
.metric-card .m-label {
  font-size: 0.7rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: 600;
  margin-bottom: 0.3rem;
}
.metric-card .m-value {
  font-size: 1.45rem;
  font-weight: 800;
    background: linear-gradient(135deg, #9ef2ff, #34b8ff);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

/* ── ROUGE Cards ────────────────────────────────── */
.rouge-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 0.8rem; margin: 0.8rem 0; }
.rouge-card {
    background: linear-gradient(135deg, rgba(21,201,192,0.2) 0%, rgba(52,184,255,0.2) 100%);
    border: 1px solid rgba(52,184,255,0.35);
  border-radius: var(--radius);
  padding: 1rem;
  text-align: center;
  backdrop-filter: blur(10px);
}
.rouge-card .r-label { font-size: 0.72rem; color: #9be8ff; font-weight: 600; letter-spacing: 0.07em; text-transform: uppercase; }
.rouge-card .r-value { font-size: 1.6rem; font-weight: 800; color: #e0e7ff; margin-top: 0.2rem; }

/* ── Keyword Pills ──────────────────────────────── */
.kw-pill {
  display: inline-block;
    background: linear-gradient(135deg, rgba(21,201,192,0.2), rgba(52,184,255,0.2));
    border: 1px solid rgba(52,184,255,0.4);
    color: #b5e9ff;
  padding: 0.28rem 0.9rem;
  border-radius: 999px;
  font-size: 0.82rem;
  font-weight: 500;
  margin: 0.25rem 0.18rem;
  transition: background 0.2s, border-color 0.2s;
  cursor: default;
}
.kw-pill:hover {
    background: linear-gradient(135deg, rgba(21,201,192,0.45), rgba(52,184,255,0.4));
    border-color: rgba(52,184,255,0.72);
}

/* ── Bullet Points ──────────────────────────────── */
.bullet-item {
  display: flex;
  align-items: flex-start;
  gap: 0.7rem;
  padding: 0.55rem 0;
    border-bottom: 1px solid rgba(52,184,255,0.12);
  line-height: 1.65;
  font-size: 0.96rem;
  color: var(--text-primary);
}
.bullet-item:last-child { border-bottom: none; }
.bullet-dot {
  width: 7px; height: 7px; min-width: 7px;
  background: linear-gradient(135deg, var(--accent1), var(--accent2));
  border-radius: 50%;
  margin-top: 0.55rem;
}

/* ── Comparison Boxes ───────────────────────────── */
.comparison-box {
  background: rgba(10,15,35,0.6);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem 1.2rem;
  font-size: 0.91rem;
  line-height: 1.7;
  max-height: 420px;
  overflow-y: auto;
  color: var(--text-primary);
  scrollbar-width: thin;
  scrollbar-color: var(--accent1) transparent;
}
.comparison-box::-webkit-scrollbar { width: 5px; }
.comparison-box::-webkit-scrollbar-thumb { background: var(--accent1); border-radius: 99px; }

/* ── Paragraph Summary ──────────────────────────── */
.para-summary {
  line-height: 1.85;
  font-size: 0.97rem;
  color: var(--text-primary);
  padding: 0.5rem 0;
}
.para-summary p { margin-bottom: 0.85rem; }

/* ── Simplified Callout ─────────────────────────── */
.simplified-box {
  background: linear-gradient(135deg, rgba(6,182,212,0.12), rgba(99,102,241,0.1));
  border: 1px solid rgba(6,182,212,0.3);
  border-left: 3px solid var(--accent3);
  border-radius: var(--radius);
  padding: 1rem 1.4rem;
  font-size: 0.95rem;
  line-height: 1.75;
  color: #e0f2fe;
}

/* ── Upload Area ─────────────────────────────────── */
[data-testid="stFileUploader"] {
  background: rgba(14, 22, 44, 0.6) !important;
  border: 2px dashed var(--border) !important;
  border-radius: var(--radius) !important;
  transition: border-color 0.25s !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--accent1) !important;
}

/* ── Buttons ─────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #0fb8ae, #198fdf) !important;
  color: white !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.95rem !important;
  padding: 0.6rem 1.5rem !important;
  transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s !important;
    box-shadow: 0 4px 15px rgba(21,201,192,0.28) !important;
  letter-spacing: 0.02em !important;
}
.stButton > button:hover {
  opacity: 0.92 !important;
  transform: translateY(-1px) !important;
    box-shadow: 0 6px 22px rgba(21,201,192,0.45) !important;
}
.stButton > button[kind="secondary"] {
  background: rgba(30, 41, 80, 0.7) !important;
  border: 1px solid var(--border) !important;
  box-shadow: none !important;
}
.stButton > button[kind="secondary"]:hover {
  border-color: var(--accent1) !important;
    box-shadow: 0 2px 12px rgba(21,201,192,0.22) !important;
}

/* ── Download Button ─────────────────────────────── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #159f7d, #2bb673) !important;
  color: white !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 14px rgba(16,185,129,0.3) !important;
  transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s !important;
}
.stDownloadButton > button:hover {
  opacity: 0.9 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(16,185,129,0.4) !important;
}

/* ── Text areas & Inputs ────────────────────────── */
textarea, .stTextInput input, .stTextArea textarea {
  background: rgba(14,22,44,0.75) !important;
  border: 1px solid var(--border) !important;
  color: var(--text-primary) !important;
  border-radius: 10px !important;
  font-family: var(--font) !important;
  font-size: 0.95rem !important;
}
textarea:focus, .stTextInput input:focus {
  border-color: var(--accent1) !important;
  box-shadow: 0 0 0 2px rgba(99,102,241,0.2) !important;
}

/* ── Select sliders / radio ─────────────────────── */
[data-testid="stRadio"] label {
  color: var(--text-primary) !important;
  font-size: 0.93rem !important;
}
[data-testid="stSelectSlider"] span { color: var(--text-primary) !important; }

/* ── Alerts / Status ────────────────────────────── */
.stAlert {
  border-radius: var(--radius) !important;
  font-size: 0.92rem !important;
}
[data-testid="stSuccessMessage"] {
  background: rgba(16,185,129,0.12) !important;
  border-color: rgba(16,185,129,0.4) !important;
  color: #6ee7b7 !important;
}
[data-testid="stWarningMessage"] {
  background: rgba(245,158,11,0.1) !important;
  border-color: rgba(245,158,11,0.35) !important;
  color: #fcd34d !important;
}
[data-testid="stErrorMessage"] {
  background: rgba(239,68,68,0.1) !important;
  border-color: rgba(239,68,68,0.35) !important;
  color: #fca5a5 !important;
}

/* ── Expanders ──────────────────────────────────── */
[data-testid="stExpander"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary {
  color: var(--text-primary) !important;
  font-weight: 500 !important;
}

/* ── Progress Bar ───────────────────────────────── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--accent1), var(--accent2), var(--accent3)) !important;
  border-radius: 99px !important;
}
.stProgress > div > div {
  background: rgba(99,102,241,0.15) !important;
  border-radius: 99px !important;
}

/* ── Metrics override ───────────────────────────── */
[data-testid="stMetricValue"] {
  font-size: 1.5rem !important;
  font-weight: 800 !important;
    color: #9eeeff !important;
}
[data-testid="stMetricLabel"] {
  color: var(--text-muted) !important;
  font-size: 0.75rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.06em !important;
}

/* ── Divider ─────────────────────────────────────── */
hr {
  border: none !important;
  border-top: 1px solid var(--border) !important;
  margin: 1.4rem 0 !important;
}

/* ── Code blocks ─────────────────────────────────── */
code, pre {
  background: rgba(10,15,35,0.7) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
    color: #9ee8ff !important;
  font-family: var(--mono) !important;
}

/* ── Footer ──────────────────────────────────────── */
.footer-text {
  text-align: center;
  color: var(--text-muted);
  font-size: 0.82rem;
  padding: 1rem 0 0.5rem;
  letter-spacing: 0.02em;
}
.footer-text span { color: var(--accent1); font-weight: 600; }

/* ── Badge ───────────────────────────────────────── */
.badge {
  display: inline-block;
    background: rgba(21,201,192,0.2);
    border: 1px solid rgba(21,201,192,0.4);
    color: #aef2ef;
  font-size: 0.72rem;
  font-weight: 600;
  padding: 0.15rem 0.6rem;
  border-radius: 99px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-left: 0.5rem;
  vertical-align: middle;
}

/* ── Sidebar success ───────────────────────────── */
[data-testid="stSidebar"] .stAlert { font-size: 0.82rem !important; }

/* ── Multiselect ─────────────────────────────────── */
[data-testid="stMultiSelect"] > div {
  background: rgba(14,22,44,0.75) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background: rgba(21,201,192,0.28) !important;
  border-radius: 6px !important;
}

/* ── Checkbox ─────────────────────────────────────── */
[data-testid="stCheckbox"] label { color: var(--text-primary) !important; }

/* ── Caption ─────────────────────────────────────── */
.stCaption, small { color: var(--text-muted) !important; font-size: 0.8rem !important; }

/* Q&A answer highlight */
.qa-answer-box {
    background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(52,184,255,0.10));
  border-left: 3px solid var(--success);
  border-radius: 0 var(--radius) var(--radius) 0;
  padding: 0.9rem 1.2rem;
  color: #d1fae5;
  font-size: 0.96rem;
  line-height: 1.7;
}

@media (max-width: 980px) {
    .workflow-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .rouge-grid { grid-template-columns: 1fr; }
}

@media (max-width: 640px) {
    h1.hero-title { font-size: 2.05rem; }
    .hero-shell { padding: 0.95rem 1rem; }
    .workflow-grid { grid-template-columns: 1fr; gap: 0.5rem; }
    .metric-grid { grid-template-columns: 1fr; }
}

/* ── Faithfulness Scanner ────────────────────────── */
.faith-row {
    display: flex; align-items: flex-start; gap: 0.8rem;
    padding: 0.6rem 0.2rem;
    border-bottom: 1px solid rgba(52,184,255,0.10);
}
.faith-row:last-child { border-bottom: none; }
.faith-ind {
    width: 10px; height: 10px; min-width: 10px;
    border-radius: 50%; margin-top: 0.4rem;
}
.faith-ind.f-ok { background: #3ddc97; box-shadow: 0 0 8px rgba(61,220,151,0.5); }
.faith-ind.f-warn { background: #f2c14e; box-shadow: 0 0 8px rgba(242,193,78,0.5); }
.faith-ind.f-bad { background: #ef4444; box-shadow: 0 0 8px rgba(239,68,68,0.5); }
.faith-text { flex: 1; font-size: 0.91rem; line-height: 1.6; color: var(--text-primary); }
.faith-score-tag {
    font-size: 0.72rem; color: var(--text-muted); font-weight: 600;
    min-width: 42px; text-align: right;
}
.faith-banner {
    display: flex; align-items: center; gap: 1rem;
    padding: 0.8rem 1.2rem;
    background: rgba(8,31,48,0.6);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 0.8rem;
}
.faith-big {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #3ddc97, #34b8ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.faith-lbl {
    font-size: 0.8rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600;
}

/* ── Readability Comparison ──────────────────────── */
.read-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; margin: 0.8rem 0; }
.read-card {
    background: var(--bg-card2); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 1rem 1.2rem;
}
.read-card-title {
    font-size: 0.72rem; color: var(--accent1);
    text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; margin-bottom: 0.5rem;
}
.read-row {
    display: flex; justify-content: space-between;
    padding: 0.28rem 0; border-bottom: 1px solid rgba(52,184,255,0.08); font-size: 0.87rem;
}
.read-row:last-child { border-bottom: none; }
.read-lbl { color: var(--text-muted); }
.read-val { color: var(--text-primary); font-weight: 600; }
.read-improve {
    background: linear-gradient(135deg, rgba(61,220,151,0.12), rgba(52,184,255,0.08));
    border: 1px solid rgba(61,220,151,0.3);
    border-radius: var(--radius); padding: 0.7rem 1rem; margin-top: 0.8rem; text-align: center;
}
.read-improve-val {
    font-size: 1.7rem; font-weight: 800;
    background: linear-gradient(135deg, #3ddc97, #34b8ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.read-improve-lbl {
    font-size: 0.76rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; margin-top: 0.15rem;
}

/* ── Section Summary Cards ──────────────────────── */
.sec-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 0.9rem 1.2rem;
    margin-bottom: 0.6rem; transition: border-color 0.2s;
}
.sec-card:hover { border-color: var(--border-glow); }
.sec-title { color: var(--accent1); font-size: 0.93rem; font-weight: 700; margin-bottom: 0.35rem; }
.sec-text { color: var(--text-primary); font-size: 0.91rem; line-height: 1.7; }
.sec-meta { font-size: 0.73rem; color: var(--text-muted); margin-top: 0.3rem; }

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# HELPER FUNCTIONS  (unchanged logic, same as original)
# ─────────────────────────────────────────────────────────

def detect_language(text: str):
    """
    Detect the primary language of the input text.

    Returns:
        Tuple of (language_code, confidence).
        Falls back to ('en', 0.0) when detection fails.
    """
    try:
        from langdetect import detect_langs
        results = detect_langs(text[:3000])  # sample for speed
        top = results[0]
        return str(top.lang), top.prob
    except Exception:
        return "en", 0.0


def compute_rouge_scores(reference: str, summary: str):
    """Compute ROUGE scores"""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
        # Use a truncated version of the original as reference
        # (ideal: human-written summary, but for demo we use original)
        ref_truncated = reference[:5000]
        scores = scorer.score(ref_truncated, summary)
        return {
            "ROUGE-1": scores['rouge1'].fmeasure,
            "ROUGE-2": scores['rouge2'].fmeasure,
            "ROUGE-L": scores['rougeL'].fmeasure,
        }
    except ImportError:
        return {}
    except Exception:
        return {}


@st.cache_resource
def load_model():
    """
    Load BART model, tokenizer, and QA pipeline.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()

    # Load QA pipeline
    qa_device = 0 if device == "cuda" else -1
    qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad", device=qa_device)

    return model, tokenizer, device, qa_pipeline


def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF"""
    try:
        # Read file content into bytes
        pdf_bytes = pdf_file.read()

        # Reset file position for potential re-reading
        pdf_file.seek(0)

        # Create PDF reader from bytes
        pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_bytes))

        # Check if PDF has pages
        if len(pdf_reader.pages) == 0:
            st.error("PDF appears to be empty or corrupted.")
            return None

        # Extract text from all pages
        text_parts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

        # Combine all text
        full_text = "\n".join(text_parts)

        # Check if we got meaningful text
        if len(full_text.strip()) < 50:
            st.warning("Very little text extracted. This might be a scanned PDF (image-based). "
                      "Please use a text-based PDF or paste the text directly.")
            return full_text if full_text.strip() else None

        return full_text

    except PyPDF2.errors.PdfReadError as e:
        st.error(f"Invalid or corrupted PDF file: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return None


def preprocess_text(text: str):
    """Clean incoming text"""
    if not text:
        return ""

    # Remove bibliography/reference tail sections that pollute summaries.
    reference_markers = ["works cited", "references", "bibliography"]
    lower_text = text.lower()
    for marker in reference_markers:
        marker_idx = lower_text.find(marker)
        if marker_idx != -1:
            text = text[:marker_idx]
            break

    # Drop URLs and email-like text which usually appears in citations.
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Fix common OCR artifacts seen in copied PDFs.
    text = re.sub(r'\bfior\b', 'for', text, flags=re.IGNORECASE)
    text = re.sub(r'\bofi\b', 'of', text, flags=re.IGNORECASE)
    text = re.sub(r'\bdefiense\b', 'defense', text, flags=re.IGNORECASE)
    text = re.sub(r'\binfirastructure\b', 'infrastructure', text, flags=re.IGNORECASE)

    # Replace various types of whitespace with single space
    text = re.sub(r'\s+', ' ', text)

    # Remove control characters but keep standard punctuation
    # Preserves: letters, numbers, spaces, and common punctuation
    text = re.sub(r'[^\w\s.,!?;:\'\"-()\\[\\]]', ' ', text)

    # Fix multiple punctuation marks
    text = re.sub(r'\.{2,}', '.', text)
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)  # Remove space before punctuation

    # Remove very short "words" that are likely artifacts (single characters except 'a', 'I')
    text = re.sub(r'\s+[b-hj-z]\s+', ' ', text, flags=re.IGNORECASE)

    # Normalize multiple spaces again after all processing
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def clean_summary_text(summary: str, max_sentences: int = 18):
    """
    Remove noisy lines, references, and repeated content from generated summary.
    """
    if not summary:
        return ""

    summary = re.sub(r'\s+', ' ', summary).strip()
    sentences = re.split(r'(?<=[.!?])\s+', summary)

    cleaned_sentences = []
    seen = set()
    skip_patterns = [
        r'http|www\.|accessed on|works cited|references|doi|arxiv|kaggle|medium\.com|researchgate'
    ]

    for sentence in sentences:
        s = sentence.strip()
        if len(s) < 30:
            continue
        if any(re.search(pattern, s, flags=re.IGNORECASE) for pattern in skip_patterns):
            continue

        # Remove duplicate / near-duplicate sentences.
        normalized = re.sub(r'[^a-z0-9 ]', '', s.lower())
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        if normalized in seen:
            continue
        seen.add(normalized)

        cleaned_sentences.append(s)
        if len(cleaned_sentences) >= max_sentences:
            break

    return ' '.join(cleaned_sentences).strip() if cleaned_sentences else summary


def _qa_normalize_space(text: str) -> str:
    return re.sub(r'\s+', ' ', text or '').strip()


def _qa_contains_term(text: str, term: str) -> bool:
    term = (term or '').strip().lower()
    if not term:
        return False
    if ' ' in term:
        return term in text
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def _is_definition_question(question: str) -> bool:
    q = (question or '').strip().lower()
    return bool(re.match(r"^(what is|what are|what's|define|definition of|meaning of|explain)\b", q))


def _extract_question_target(question: str) -> str:
    q = _qa_normalize_space((question or '').lower().strip(' ?.!'))
    patterns = [
        r"^(?:what is|what are|what's|define|explain)\s+(.+)$",
        r"^(?:definition of|meaning of)\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, q)
        if match:
            target = match.group(1)
            target = re.sub(r"\b(in|from)\s+(this|the)\s+paper\b.*$", '', target).strip()
            target = re.sub(r"^(the|a|an)\s+", '', target).strip()
            return target
    return ''


def _extract_question_terms(question: str) -> List[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{1,}", (question or '').lower())
    return [w for w in words if w not in QA_STOPWORDS and len(w) > 2]


def _split_qa_passages(text: str, max_chars: int = 900, window_size: int = 3) -> List[str]:
    cleaned = _qa_normalize_space(text)
    if not cleaned:
        return []

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', cleaned) if len(s.strip()) > 40]
    if not sentences:
        return [cleaned[:max_chars]]

    passages = []
    step = max(1, window_size - 1)
    for idx in range(0, len(sentences), step):
        chunk = []
        current_len = 0
        for sentence in sentences[idx:idx + window_size + 1]:
            if chunk and current_len + len(sentence) + 1 > max_chars:
                break
            chunk.append(sentence)
            current_len += len(sentence) + 1
        if chunk:
            passages.append(' '.join(chunk))
        if len(passages) >= 320:
            break

    unique = []
    seen = set()
    for passage in passages:
        key = re.sub(r'\W+', ' ', passage.lower()).strip()[:200]
        if key in seen:
            continue
        seen.add(key)
        unique.append(passage)
        if len(unique) >= 240:
            break

    return unique


def _score_qa_passage(question: str, passage: str, question_terms: List[str], target_term: str) -> float:
    lowered = passage.lower()
    score = 0.0

    if target_term and _qa_contains_term(lowered, target_term):
        score += 4.0
    overlap = sum(1 for term in question_terms if _qa_contains_term(lowered, term))
    score += overlap * 1.1
    if question_terms:
        score += overlap / len(question_terms)

    if _is_definition_question(question):
        if any(cue in lowered for cue in QA_DEFINITION_CUES):
            score += 0.8
        if target_term and re.search(
            rf"{re.escape(target_term)}\s+(?:is|are|means|refers to|can be defined as|is defined as|involves)",
            lowered,
        ):
            score += 1.5

    if len(passage) < 180:
        score -= 0.35
    return score


def _extract_definition_sentence(text: str, target_term: str) -> str:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', _qa_normalize_space(text)) if s.strip()]
    if not sentences:
        return ''

    target = (target_term or '').strip().lower()
    backup = ''

    for sentence in sentences:
        lowered = sentence.lower()
        if target and target in lowered:
            if re.search(
                rf"\b{re.escape(target)}\b[^.?!]{{0,80}}\b(is|are|means|refers to|can be defined as|is defined as|involves)\b",
                lowered,
            ):
                return sentence
            if not backup:
                backup = sentence

    if backup:
        return backup
    return sentences[0]


def _extract_evidence_sentence(passage: str, answer: str, target_term: str) -> str:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', _qa_normalize_space(passage)) if s.strip()]
    if not sentences:
        return _qa_normalize_space(passage)

    answer_l = (answer or '').strip().lower()
    target_l = (target_term or '').strip().lower()

    for sentence in sentences:
        lowered = sentence.lower()
        if answer_l and answer_l in lowered and len(sentence.split()) >= 6:
            return sentence
    for sentence in sentences:
        lowered = sentence.lower()
        if target_l and target_l in lowered:
            return sentence
    return sentences[0]


def answer_question_from_text(question: str, text: str, qa_pipeline, top_k: int = 6) -> Optional[dict]:
    """Answer a question from long paper text using passage retrieval + QA reranking."""
    if not question or not text:
        return None

    cleaned_text = preprocess_text(text)
    if len(cleaned_text) < 80:
        return None

    target_term = _extract_question_target(question)
    question_terms = _extract_question_terms(question)
    passages = _split_qa_passages(cleaned_text)
    if not passages:
        passages = [cleaned_text[:1200]]

    ranked = []
    for passage in passages:
        score = _score_qa_passage(question, passage, question_terms, target_term)
        ranked.append((score, passage))
    ranked.sort(key=lambda item: item[0], reverse=True)

    top_passages = [p for score, p in ranked if score > 0][:top_k]
    if not top_passages:
        top_passages = [p for _, p in ranked[:top_k]]

    candidates = []
    for passage in top_passages:
        try:
            result = qa_pipeline(question=question, context=passage)
        except Exception:
            continue

        answer = _qa_normalize_space(str(result.get('answer', '')))
        score = float(result.get('score', 0.0))
        if not answer:
            continue

        quality = score
        answer_words = len(answer.split())
        if _is_definition_question(question):
            if answer_words >= 4:
                quality += 0.1
            elif answer_words <= 2:
                quality -= 0.12
        if answer.lower() in {"yes", "no", "it", "they", "this", "that", "true", "false"}:
            quality -= 0.18

        candidates.append({
            'answer': answer,
            'score': score,
            'quality': quality,
            'evidence': _extract_evidence_sentence(passage, answer, target_term),
        })

    definition_fallback = ''
    if _is_definition_question(question):
        definition_fallback = _extract_definition_sentence(' '.join(top_passages[:3]), target_term)

    if not candidates:
        if definition_fallback:
            return {
                'answer': definition_fallback,
                'confidence': 0.6,
                'evidence': definition_fallback,
                'mode': 'definition-fallback',
            }
        return None

    best = max(candidates, key=lambda item: item['quality'])

    should_upgrade_to_definition = (
        _is_definition_question(question)
        and bool(definition_fallback)
        and (len(best['answer'].split()) <= 2 or best['score'] < 0.22)
    )
    if should_upgrade_to_definition:
        return {
            'answer': definition_fallback,
            'confidence': max(best['score'], 0.62),
            'evidence': definition_fallback,
            'mode': 'definition-fallback',
        }

    if best['score'] < 0.08 and not definition_fallback:
        return None

    # Promote the full evidence sentence to be the primary conversational answer,
    # and demote the raw extracted span to the 'evidence' caption.
    return {
        'answer': best['evidence'].capitalize() if best['evidence'] else best['answer'].capitalize(),
        'confidence': best['score'],
        'evidence': best['answer'],
        'mode': 'qa',
    }


def chunk_text_by_tokens(text: str, tokenizer: AutoTokenizer,
                         max_tokens: int = MAX_INPUT_TOKENS,
                         chunk_overlap: int = CHUNK_OVERLAP):
    """Split text into token chunks"""
    # Tokenize the entire text to get token count
    all_tokens = tokenizer.encode(text, add_special_tokens=False)

    # If text fits in one chunk, return as-is
    if len(all_tokens) <= max_tokens - 2:  # -2 for special tokens
        return [text]

    # Split into chunks with overlap for context continuity
    chunks = []
    effective_max = max_tokens - 2  # Reserve space for special tokens

    start_idx = 0
    while start_idx < len(all_tokens):
        end_idx = min(start_idx + effective_max, len(all_tokens))

        # Get tokens for this chunk
        chunk_tokens = all_tokens[start_idx:end_idx]

        # Decode back to text
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)

        if chunk_text.strip():
            chunks.append(chunk_text)

        # Move start with overlap (except for last chunk)
        if end_idx < len(all_tokens):
            start_idx = max(0, end_idx - chunk_overlap)
        else:
            break

    return chunks if chunks else [text]


def summarize_text(text: str, model: AutoModelForSeq2SeqLM,
                   tokenizer: AutoTokenizer, device: str,
                   max_length: int = 150, min_length: int = 50,
                   performance_mode: str = "Fast"):
    """Summarize text using BART"""
    try:
        # Preprocess text
        text = preprocess_text(text)

        if len(text) < MIN_INPUT_LENGTH:
            return "Input text too short for meaningful summarization."

        # Use generation settings tuned for speed/quality trade-offs.
        settings = GENERATION_PRESETS.get(performance_mode, GENERATION_PRESETS["Fast"]).copy()

        # CPU inference is slower; cap beam width to keep latency practical.
        if device == "cpu":
            settings["num_beams"] = min(settings["num_beams"], 3)

        # Chunk text properly by token count
        chunks = chunk_text_by_tokens(text, tokenizer, chunk_overlap=settings["chunk_overlap"])
        if len(chunks) > settings["max_chunks"]:
            st.warning(
                f"Input is very long. Processing first {settings['max_chunks']} sections in {performance_mode} mode "
                f"for faster response."
            )
            chunks = chunks[:settings["max_chunks"]]

        chunk_count = len(chunks)
        summaries = []
        progress_bar = st.progress(0, text=f"Summarizing 0/{chunk_count} sections...")

        for i, chunk in enumerate(chunks):
            # Skip empty chunks
            if not chunk.strip():
                continue

            # Tokenize with proper handling
            inputs = tokenizer(
                chunk,
                return_tensors="pt",
                max_length=MAX_INPUT_TOKENS,
                truncation=True,
            )

            # Move inputs to device
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)

            # Generate summary using beam search
            # no_repeat_ngram_size prevents repetitive phrases
            with torch.no_grad():
                summary_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    min_length=min_length,
                    length_penalty=settings["length_penalty"],
                    num_beams=settings["num_beams"],
                    no_repeat_ngram_size=3,
                    forced_bos_token_id=0,
                    early_stopping=settings["early_stopping"],
                    do_sample=False,
                )

            # Decode generated tokens to text
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

            if summary.strip():
                summaries.append(summary)

            progress_pct = int(((i + 1) / chunk_count) * 100)
            progress_bar.progress(progress_pct, text=f"Summarizing {i + 1}/{chunk_count} sections...")

        # Combine summaries from all chunks
        if not summaries:
            return "Could not generate summary. Please try with different text."

        final_summary = ' '.join(summaries)

        # If multiple chunks were summarized, run a second pass to reduce repetition.
        if len(summaries) > 1 and settings["use_second_pass"] and chunk_count <= 8:
            progress_bar.progress(100, text="Generating final combined summary...")
            second_pass_input = final_summary
            # For large multi-chunk documents, allow a richer final summary.
            scaling = min(2.5, 1.0 + (chunk_count - 1) * 0.2)
            second_pass_max = min(420, max(max_length, int(max_length * scaling)))
            second_pass_min = min(second_pass_max - 20, max(min_length, int(min_length * scaling * 0.8)))

            second_inputs = tokenizer(
                second_pass_input,
                return_tensors="pt",
                max_length=MAX_INPUT_TOKENS,
                truncation=True,
            )

            with torch.no_grad():
                second_pass_ids = model.generate(
                    input_ids=second_inputs["input_ids"].to(device),
                    attention_mask=second_inputs["attention_mask"].to(device),
                    max_length=second_pass_max,
                    min_length=second_pass_min,
                    length_penalty=settings["length_penalty"],
                    num_beams=settings["num_beams"],
                    no_repeat_ngram_size=3,
                    forced_bos_token_id=0,
                    early_stopping=settings["early_stopping"],
                    do_sample=False,
                )

            final_summary = tokenizer.decode(second_pass_ids[0], skip_special_tokens=True)

        progress_bar.empty()

        # Clean up the final summary
        final_summary = re.sub(r'\s+', ' ', final_summary).strip()
        max_clean_sentences = min(30, max(18, 14 + chunk_count * 2))
        final_summary = clean_summary_text(final_summary, max_sentences=max_clean_sentences)

        return final_summary

    except torch.cuda.OutOfMemoryError:
        st.error("GPU memory exhausted. Try with shorter text or restart the application.")
        return None
    except Exception as e:
        st.error(f"Error during summarization: {str(e)}")
        return None


def generate_bullet_points(summary: str):
    """Convert summary to bullets"""
    # Split on sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+', summary)

    # Filter and clean
    bullets = []
    for sentence in sentences:
        sentence = sentence.strip()
        # Only include substantial sentences
        if len(sentence) > 15 and not sentence.isspace():
            # Capitalize first letter if needed
            if sentence[0].islower():
                sentence = sentence[0].upper() + sentence[1:]
            # Ensure ends with punctuation
            if sentence[-1] not in '.!?':
                sentence += '.'
            bullets.append(sentence)

    return bullets[:MAX_BULLETS]


def format_summary_paragraphs(text: str,
                              sentences_per_paragraph: int = 3,
                              max_paragraph_chars: int = 420):
    """Format text to paragraphs"""
    if not text:
        return ""

    normalized = re.sub(r'\s+', ' ', text).strip()

    # Split on sentence boundaries while preserving punctuation.
    sentences = re.split(r'(?<=[.!?])\s+', normalized)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    # Fallback for text that lacks clear punctuation boundaries.
    if not sentences:
        return normalized

    paragraphs: List[str] = []
    current: List[str] = []

    for sentence in sentences:
        current.append(sentence)
        current_text = " ".join(current)

        if len(current) >= sentences_per_paragraph or len(current_text) >= max_paragraph_chars:
            paragraphs.append(current_text)
            current = []

    if current:
        paragraphs.append(" ".join(current))

    # Markdown paragraph break = one blank line.
    return "\n\n".join(paragraphs)


def simplify_text(summary: str, model: AutoModelForSeq2SeqLM,
                  tokenizer: AutoTokenizer, device: str):
    """Simplify summary text"""
    try:
        # Create a prompt that encourages simpler output
        prompt = f"In simple words: {summary}"

        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=MAX_INPUT_TOKENS,
            truncation=True,
        )

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        # Generate with parameters favoring simpler output
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=100,
                min_length=20,
                length_penalty=1.0,
                num_beams=3,
                no_repeat_ngram_size=2,
                forced_bos_token_id=0,
                do_sample=False,
            )

        simplified = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Fallback: if BART doesn't simplify well, do basic word replacement
        if len(simplified) < 10 or simplified == summary:
            simplified = summary
            replacements = {
                "utilize": "use",
                "demonstrate": "show",
                "implement": "build",
                "furthermore": "also",
                "therefore": "so",
                "consequently": "so",
                "methodology": "method",
                "subsequently": "then",
                "approximately": "about",
                "significant": "important",
                "facilitate": "help",
                "preliminary": "early",
                "comprehensive": "complete"
            }
            for old, new in replacements.items():
                simplified = re.sub(rf'\b{old}\b', new, simplified, flags=re.IGNORECASE)

        return simplified

    except Exception:
        # Fallback to basic simplification
        simplified = summary
        replacements = {
            "utilize": "use",
            "demonstrate": "show",
            "furthermore": "also",
            "therefore": "so"
        }
        for old, new in replacements.items():
            simplified = re.sub(rf'\b{old}\b', new, simplified, flags=re.IGNORECASE)
        return simplified


def extract_keywords(text: str, max_keywords: int = 8):
    """Extract top keywords using RAKE algorithm."""
    try:
        r = Rake(max_length=3)
        r.extract_keywords_from_text(text)
        return r.get_ranked_phrases()[:max_keywords]
    except Exception:
        return []


def _fallback_keywords_from_summary(summary: str, max_keywords: int = 10) -> List[str]:
    """Fallback keywords when RAKE returns empty output."""
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]{4,}", summary.lower())
    stop = {
        "about", "after", "because", "between", "their", "there", "which", "while",
        "using", "these", "those", "where", "when", "study", "paper", "research",
        "results", "method", "methods", "model", "models", "based", "approach",
        "analysis", "significant", "important", "conclusion", "findings",
    }
    freq = {}
    for token in tokens:
        if token in stop:
            continue
        freq[token] = freq.get(token, 0) + 1
    ranked = sorted(freq.items(), key=lambda item: item[1], reverse=True)
    return [word.title() for word, _ in ranked[:max_keywords]]


_ACRONYMS = {
    "ai", "ml", "nlp", "cnn", "rnn", "gan", "vae", "llm", "bart", "bert",
    "fpga", "gpu", "cpu", "ram", "tcp", "udp", "dns", "tls", "ssh", "sql",
    "ddos", "ids", "ips", "iot", "api", "qa",
}

_LOW_SIGNAL_WORDS = {
    "also", "aids", "helps", "help", "provides", "provide", "offering", "offer",
    "offers", "takes", "take", "actions", "action", "study", "paper", "research",
    "process", "system", "approach", "solution", "analysis", "detailed", "information",
    "insights", "emerges", "balanced", "supporting", "shows", "show", "result", "results",
    "play", "plays", "due", "time", "timel", "important", "role", "roles",
}

_TOKEN_FIXUPS = {
    "timel": "time",
    "packett": "packet",
    "virtuai": "virtual",
    "machlne": "machine",
    "fiow": "flow",
    "scaiability": "scalability",
}


def _smart_token_case(token: str) -> str:
    """Render token casing while preserving acronyms."""
    low = token.lower()
    if low in _ACRONYMS:
        return low.upper()
    if token.isupper() and len(token) <= 5:
        return token
    return token.capitalize()


def _clean_phrase_label(phrase: str) -> str:
    """Normalize raw phrase into cleaner concept-map label text."""
    text = str(phrase).strip().lower()
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""

    tokens = text.split()
    tokens = [_TOKEN_FIXUPS.get(tok, tok) for tok in tokens]

    # Remove low-signal leading/trailing words.
    while tokens and tokens[0] in _LOW_SIGNAL_WORDS:
        tokens.pop(0)
    while tokens and tokens[-1] in _LOW_SIGNAL_WORDS:
        tokens.pop()

    # Remove low-signal interior words when phrase still has enough content.
    if len(tokens) >= 3:
        tokens = [tok for tok in tokens if tok not in _LOW_SIGNAL_WORDS]

    # Remove very short noise except known acronyms.
    filtered = []
    for tok in tokens:
        if len(tok) <= 2 and tok not in _ACRONYMS:
            continue
        filtered.append(tok)

    # Collapse duplicates while preserving order.
    deduped = []
    seen = set()
    for tok in filtered:
        if tok in seen:
            continue
        seen.add(tok)
        deduped.append(tok)

    if not deduped:
        return ""

    # Keep labels concise for readability.
    deduped = deduped[:4]

    return " ".join(_smart_token_case(tok) for tok in deduped)


def _phrase_quality_score(phrase: str) -> float:
    """Heuristic quality score for phrase ranking."""
    tokens = phrase.lower().split()
    if not tokens:
        return -999.0

    score = 0.0
    score += min(4, len(tokens)) * 1.8
    score -= abs(len(tokens) - 3) * 0.5

    low_hits = sum(tok in _LOW_SIGNAL_WORDS for tok in tokens)
    score -= low_hits * 1.25

    acronym_hits = sum(tok in _ACRONYMS for tok in tokens)
    score += acronym_hits * 1.3

    if len(tokens) == 1 and tokens[0] in _LOW_SIGNAL_WORDS:
        score -= 4.0
    if any(tok in {"provide", "provides", "also", "aids", "take", "action"} for tok in tokens):
        score -= 2.5

    return score


def _extract_ngram_phrases(summary: str, max_candidates: int = 40) -> List[str]:
    """Extract lightweight bigram/trigram concept candidates from summary text."""
    stop = {
        "the", "a", "an", "and", "or", "for", "with", "from", "into", "onto", "over",
        "under", "between", "within", "that", "this", "these", "those", "which", "while",
        "using", "used", "such", "their", "there", "where", "when", "have", "has", "had",
        "were", "was", "are", "is", "be", "been", "being", "can", "could", "will", "would",
        "should", "may", "might", "very", "more", "most", "high", "low", "new", "old",
    }

    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", summary.lower())
    words = [_TOKEN_FIXUPS.get(w, w) for w in words]
    words = [w for w in words if w not in stop and w not in _LOW_SIGNAL_WORDS]

    candidates = Counter()
    for n in (2, 3):
        for idx in range(0, max(0, len(words) - n + 1)):
            gram = words[idx:idx + n]
            if gram[0] in _LOW_SIGNAL_WORDS or gram[-1] in _LOW_SIGNAL_WORDS:
                continue
            phrase = " ".join(gram)
            candidates[phrase] += 1

    ranked = [phrase for phrase, _ in candidates.most_common(max_candidates)]
    return ranked


def _derive_center_label(summary: str) -> str:
    """Build a robust center label from the most informative terms."""
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", summary.lower())
    words = [_TOKEN_FIXUPS.get(w, w) for w in words]
    words = [w for w in words if w not in _LOW_SIGNAL_WORDS]
    if not words:
        return "Core Topic"

    top = [w for w, _ in Counter(words).most_common(3)]
    return " ".join(_smart_token_case(w) for w in top)


def _normalize_keywords(keywords: List[str], max_nodes: int = 10) -> List[str]:
    """Normalize, score, deduplicate, and rank concept labels."""
    scored = {}
    for kw in keywords:
        cleaned = _clean_phrase_label(kw)
        if len(cleaned) < 3:
            continue
        score = _phrase_quality_score(cleaned)
        key = cleaned.lower()
        prev = scored.get(key)
        if prev is None or score > prev[0]:
            scored[key] = (score, cleaned)

    ranked = sorted(scored.values(), key=lambda item: item[0], reverse=True)
    labels = [item[1] for item in ranked]

    # Remove near-duplicate labels based on token overlap.
    selected = []
    for label in labels:
        tokens = set(label.lower().split())
        too_close = False
        for existing in selected:
            existing_tokens = set(existing.lower().split())
            overlap = len(tokens & existing_tokens)
            if overlap and (overlap / max(1, min(len(tokens), len(existing_tokens)))) >= 0.75:
                too_close = True
                break
        if not too_close:
            selected.append(label)
        if len(selected) >= max_nodes:
            break

    return selected[:max_nodes]


def _build_concept_labels(summary: str, keywords: List[str], max_nodes: int = 8) -> Tuple[str, List[str]]:
    """Prepare center and outer labels with quality filtering."""
    seed_labels = _normalize_keywords(list(keywords), max_nodes=max_nodes + 3)
    ngram_labels = _normalize_keywords(_extract_ngram_phrases(summary, max_candidates=40),
                                       max_nodes=max_nodes + 6)

    labels = list(seed_labels)
    existing = {label.lower() for label in labels}
    for label in ngram_labels:
        if label.lower() in existing:
            continue
        labels.append(label)
        existing.add(label.lower())

    # Remove highly similar labels across combined pools.
    merged = []
    for label in labels:
        label_tokens = set(label.lower().split())
        is_similar = False
        for existing_label in merged:
            existing_tokens = set(existing_label.lower().split())
            overlap = len(label_tokens & existing_tokens)
            similarity = overlap / max(1, min(len(label_tokens), len(existing_tokens)))
            if similarity >= 0.75:
                is_similar = True
                break
        if not is_similar:
            merged.append(label)
    labels = merged

    if not labels:
        labels = _normalize_keywords(_fallback_keywords_from_summary(summary, max_keywords=max_nodes + 4),
                                     max_nodes=max_nodes + 4)
        seed_labels = list(labels)

    center = ""
    for label in (seed_labels + labels):
        token_count = len(label.split())
        has_low_signal = any(tok in _LOW_SIGNAL_WORDS for tok in label.lower().split())
        if 2 <= token_count <= 4 and _phrase_quality_score(label) > 1.8 and not has_low_signal:
            center = label
            break

    if not center:
        center = _derive_center_label(summary)

    center_tokens = set(center.lower().split())
    outer = []
    for label in labels:
        if label.lower() == center.lower():
            continue
        label_tokens = set(label.lower().split())
        if any(tok in _LOW_SIGNAL_WORDS for tok in label_tokens):
            continue
        if center_tokens:
            overlap_ratio = len(label_tokens & center_tokens) / max(1, min(len(label_tokens), len(center_tokens)))
            if overlap_ratio >= 0.67:
                continue
        outer.append(label)
        if len(outer) >= (max_nodes - 1):
            break
    if not outer:
        outer = ["Method Design", "Key Findings", "System Impact", "Future Scope"]

    return center, outer


def generate_diffusion_concept_map(summary: str, keywords: List[str]) -> Optional[bytes]:
    """
    Convert summary keywords into a clean, diffusion-style concept map PNG.
    Returns image bytes or None on failure.
    """
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
    except Exception:
        return None

    center_label, outer_labels = _build_concept_labels(summary, keywords, max_nodes=8)

    width, height = 1600, 980
    cx, cy = width // 2, height // 2 + 20

    base = Image.new("RGBA", (width, height), (5, 13, 22, 255))
    bg_draw = ImageDraw.Draw(base, "RGBA")

    # Subtle vertical gradient background.
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(4 + 4 * t)
        g = int(14 + 14 * t)
        b = int(24 + 26 * t)
        bg_draw.line([(0, y), (width, y)], fill=(r, g, b, 255))

    # Atmospheric halos for diffusion feel.
    atmosphere = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    atmosphere_draw = ImageDraw.Draw(atmosphere, "RGBA")
    atmosphere_draw.ellipse((cx - 560, cy - 560, cx + 560, cy + 560), fill=(21, 201, 192, 26))
    atmosphere_draw.ellipse((cx - 420, cy - 420, cx + 420, cy + 420), fill=(52, 184, 255, 22))
    atmosphere_draw.ellipse((cx - 300, cy - 300, cx + 300, cy + 300), outline=(52, 184, 255, 36), width=2)
    atmosphere = atmosphere.filter(ImageFilter.GaussianBlur(16))
    base = Image.alpha_composite(base, atmosphere)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 40)
        font_center = ImageFont.truetype("arialbd.ttf", 26)
        font_node = ImageFont.truetype("arial.ttf", 22)
        font_meta = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font_title = ImageFont.load_default()
        font_center = ImageFont.load_default()
        font_node = ImageFont.load_default()
        font_meta = ImageFont.load_default()

    def measure_text(draw_obj, text, font):
        try:
            bbox = draw_obj.textbbox((0, 0), text, font=font)
            return bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            return font.getsize(text)

    def wrap_label(draw_obj, text, font, max_chars=17):
        words = text.split()
        if not words:
            return [text]
        lines = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            width_px, _ = measure_text(draw_obj, candidate, font)
            if len(candidate) <= max_chars and width_px <= 250:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines[:3]

    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer, "RGBA")
    line_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    line_draw = ImageDraw.Draw(line_layer, "RGBA")

    def draw_node(draw_obj, glow_obj, center_xy, label, is_center=False):
        x, y = center_xy
        font = font_center if is_center else font_node
        text_lines = wrap_label(draw_obj, label, font, max_chars=16 if is_center else 18)
        line_sizes = [measure_text(draw_obj, line, font) for line in text_lines]

        text_w = max((size[0] for size in line_sizes), default=90)
        text_h = sum(size[1] for size in line_sizes) + max(0, (len(text_lines) - 1) * 5)

        pad_x = 28 if is_center else 22
        pad_y = 18 if is_center else 14
        box_w = text_w + pad_x * 2
        box_h = text_h + pad_y * 2

        x0, y0 = x - box_w // 2, y - box_h // 2
        x1, y1 = x + box_w // 2, y + box_h // 2
        radius = 30 if is_center else 24

        if is_center:
            fill = (10, 50, 72, 230)
            border = (96, 230, 255, 220)
            glow = (52, 184, 255, 155)
            text_color = (228, 250, 255, 255)
        else:
            fill = (8, 34, 52, 220)
            border = (83, 201, 255, 190)
            glow = (21, 201, 192, 120)
            text_color = (208, 241, 255, 255)

        glow_obj.rounded_rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), radius=radius + 3, fill=glow)
        draw_obj.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=fill, outline=border, width=2)

        text_y = y - text_h // 2
        for i, line in enumerate(text_lines):
            line_w, line_h = line_sizes[i]
            text_x = x - line_w // 2
            draw_obj.text((text_x, text_y), line, font=font, fill=text_color)
            text_y += line_h + 5

    # Compute cleaner radial layout with optional second ring for readability.
    count = len(outer_labels)
    positions = []
    if count <= 6:
        rings = [outer_labels]
        radii = [315]
    else:
        rings = [outer_labels[:6], outer_labels[6:]]
        radii = [300, 430]

    for ring_idx, ring_labels in enumerate(rings):
        ring_count = len(ring_labels)
        if ring_count == 0:
            continue
        offset = (math.pi / ring_count) * (0.5 if ring_idx % 2 else 0.0)
        for i, label in enumerate(ring_labels):
            angle = (2 * math.pi * i / ring_count) - (math.pi / 2) + offset
            x = int(cx + radii[ring_idx] * math.cos(angle))
            y = int(cy + radii[ring_idx] * math.sin(angle))
            positions.append((x, y, label))

    # Draw connection lines.
    for x, y, _ in positions:
        glow_draw.line([(cx, cy), (x, y)], fill=(52, 184, 255, 110), width=8)
        line_draw.line([(cx, cy), (x, y)], fill=(121, 225, 255, 170), width=2)

    # Node layers.
    for x, y, label in positions:
        draw_node(line_draw, glow_draw, (x, y), label, is_center=False)
    draw_node(line_draw, glow_draw, (cx, cy), center_label, is_center=True)

    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(12))
    base = Image.alpha_composite(base, glow_layer)
    base = Image.alpha_composite(base, line_layer)

    # Title and metadata.
    final_draw = ImageDraw.Draw(base, "RGBA")
    final_draw.text((58, 42), "Diffusion Concept Map", fill=(176, 237, 255, 255), font=font_title)
    final_draw.text((58, 95), "Generated from summary keywords", fill=(121, 169, 201, 255), font=font_meta)

    # Soft frame.
    final_draw.rounded_rectangle((18, 18, width - 18, height - 18), radius=20,
                                 outline=(52, 184, 255, 74), width=2)

    output = BytesIO()
    base.convert("RGB").save(output, format="PNG")
    return output.getvalue()


def _contains_term(text: str, term: str) -> bool:
    """Check whether a term appears in text (supports single and multi-word terms)."""
    if " " in term:
        return term in text
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def _build_agreement_points(term_sets: List[List[str]], doc_count: int, max_points: int = 5) -> List[str]:
    """Find themes appearing in most papers."""
    if doc_count <= 1:
        return []

    threshold = max(2, math.ceil(doc_count * 0.6))
    counter = Counter()
    for terms in term_sets:
        for term in set(terms):
            counter[term] += 1

    candidates = [
        (term, count)
        for term, count in counter.items()
        if count >= threshold and not any(tok in _LOW_SIGNAL_WORDS for tok in term.lower().split())
    ]
    candidates.sort(key=lambda item: (item[1], len(item[0])), reverse=True)

    points = [f"{term} is consistently reported across {count}/{doc_count} papers."
              for term, count in candidates[:max_points]]
    return points


def _build_conflict_points(doc_summaries: List[dict], max_points: int = 4) -> List[str]:
    """Detect conflict cues between paper summaries."""
    if len(doc_summaries) < 2:
        return []

    contrasts = [
        {
            "label": "performance impact",
            "positive": ["improve", "improves", "improved", "outperform", "outperforms", "higher accuracy"],
            "negative": ["degrade", "degrades", "degraded", "underperform", "underperforms", "lower accuracy"],
        },
        {
            "label": "latency behavior",
            "positive": ["low latency", "reduced latency", "faster"],
            "negative": ["high latency", "increased latency", "slower"],
        },
        {
            "label": "security posture",
            "positive": ["secure", "robust", "resilient", "defense"],
            "negative": ["vulnerable", "attack", "risk", "exposed"],
        },
        {
            "label": "resource usage",
            "positive": ["efficient", "lower cost", "reduced overhead"],
            "negative": ["expensive", "higher cost", "heavy overhead"],
        },
    ]

    lowered = [(doc["name"], doc["summary"].lower()) for doc in doc_summaries]
    points = []
    seen = set()

    for contrast in contrasts:
        pos_docs = []
        neg_docs = []
        pos_term = None
        neg_term = None

        for name, text in lowered:
            hit_pos = next((term for term in contrast["positive"] if _contains_term(text, term)), None)
            hit_neg = next((term for term in contrast["negative"] if _contains_term(text, term)), None)
            if hit_pos:
                pos_docs.append(name)
                pos_term = pos_term or hit_pos
            if hit_neg:
                neg_docs.append(name)
                neg_term = neg_term or hit_neg

        if pos_docs and neg_docs and set(pos_docs) != set(neg_docs):
            key = (contrast["label"], tuple(sorted(pos_docs)), tuple(sorted(neg_docs)))
            if key in seen:
                continue
            seen.add(key)
            points.append(
                f"On {contrast['label']}, some papers report '{pos_term}' ({', '.join(pos_docs[:2])}) "
                f"while others report '{neg_term}' ({', '.join(neg_docs[:2])})."
            )
            if len(points) >= max_points:
                break

    if points:
        return points

    # Fallback when direct antonym cues are sparse.
    fallback = []
    for i in range(len(doc_summaries) - 1):
        a = doc_summaries[i]
        b = doc_summaries[i + 1]
        a_terms = a.get("terms", [])
        b_terms = b.get("terms", [])
        if not a_terms or not b_terms:
            continue
        if a_terms[0].lower() != b_terms[0].lower():
            fallback.append(
                f"{a['name']} emphasizes '{a_terms[0]}', whereas {b['name']} prioritizes '{b_terms[0]}'."
            )
        if len(fallback) >= max_points:
            break

    return fallback


def synthesize_multi_documents(papers: List[dict], model, tokenizer, device: str,
                               performance_mode: str = "Balanced") -> Optional[dict]:
    """
    Summarize 3-5 related papers and generate a comparative synthesis
    with agreement/conflict points.
    """
    processed = []
    combined_corpus = []

    for idx, paper in enumerate(papers):
        name = paper.get("name", f"Paper {idx + 1}")
        text = preprocess_text(paper.get("text", ""))
        if len(text) < MIN_INPUT_LENGTH:
            continue

        per_paper_summary = summarize_text(
            text,
            model,
            tokenizer,
            device,
            max_length=140,
            min_length=60,
            performance_mode=performance_mode,
        )
        if not per_paper_summary:
            continue

        terms = extract_keywords(text, max_keywords=12)
        terms = _normalize_keywords(terms, max_nodes=10)
        if not terms:
            terms = _normalize_keywords(extract_keywords(per_paper_summary, max_keywords=12), max_nodes=10)
        if not terms:
            terms = _normalize_keywords(_fallback_keywords_from_summary(per_paper_summary, max_keywords=10),
                                        max_nodes=10)

        processed.append({
            "name": name,
            "summary": per_paper_summary,
            "terms": terms,
        })

        # Keep corpus bounded for QA/statistics while retaining key evidence.
        combined_corpus.append(f"{name}: {text[:18000]}")

    if len(processed) < 3:
        return None

    doc_count = len(processed)
    term_sets = [doc["terms"] for doc in processed]
    agreements = _build_agreement_points(term_sets, doc_count)
    conflicts = _build_conflict_points(processed)

    # Unique paper contributions based on terms that occur in only one paper.
    term_counter = Counter()
    for terms in term_sets:
        for term in set(terms):
            term_counter[term] += 1

    unique_points = []
    for doc in processed:
        unique_terms = [term for term in doc["terms"] if term_counter[term] == 1][:2]
        if unique_terms:
            unique_points.append(f"{doc['name']}: {', '.join(unique_terms)}")

    synthesis_source_parts = []
    for doc in processed:
        synthesis_source_parts.append(
            f"{doc['name']} findings: {doc['summary']} Key themes: {', '.join(doc['terms'][:6])}."
        )
    if agreements:
        synthesis_source_parts.append("Consensus evidence: " + " ".join(agreements))
    if conflicts:
        synthesis_source_parts.append("Divergence evidence: " + " ".join(conflicts))

    synthesis_source = " ".join(synthesis_source_parts)

    synthesis = summarize_text(
        synthesis_source,
        model,
        tokenizer,
        device,
        max_length=260,
        min_length=120,
        performance_mode="Quality" if performance_mode != "Fast" else "Balanced",
    )

    if not synthesis:
        synthesis = " ".join(doc["summary"] for doc in processed)

    return {
        "synthesis": synthesis,
        "agreements": agreements,
        "conflicts": conflicts,
        "unique_points": unique_points,
        "documents": processed,
        "combined_corpus": "\n\n".join(combined_corpus),
    }


def generate_pdf_report(original_len: int, summary_len: int, compression: float,
                        summary: str, bullets: List[str], rouge: dict, keywords: List[str]):
    """Generate a formatted PDF report."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Research Paper Summary Report", ln=True, align='C')
    pdf.set_font("Arial", '', 10)
    pdf.cell(0, 10, f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
    pdf.ln(5)

    # Stats
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Statistics", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 8, f"Original Length: {original_len:,} characters", ln=True)
    pdf.cell(0, 8, f"Summary Length: {summary_len:,} characters", ln=True)
    pdf.cell(0, 8, f"Compression Ratio: {compression:.1f}%", ln=True)
    pdf.ln(5)

    # ROUGE
    if rouge:
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "ROUGE Evaluation Scores", ln=True)
        pdf.set_font("Arial", '', 11)
        for metric, score in rouge.items():
            pdf.cell(0, 8, f"{metric}: {score:.4f}", ln=True)
        pdf.ln(5)

    # Keywords
    if keywords:
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "Key Phrases", ln=True)
        pdf.set_font("Arial", '', 11)
        # Handle UTF-8 safely by replacing unknown chars with '?'
        safe_kw = ", ".join(keywords).encode('latin-1', 'replace').decode('latin-1')
        pdf.write(8, safe_kw)
        pdf.ln(10)

    # Summary
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Paragraph Summary", ln=True)
    pdf.set_font("Arial", '', 11)
    safe_summary = summary.encode('latin-1', 'replace').decode('latin-1')
    pdf.write(8, safe_summary)
    pdf.ln(10)

    # Bullets
    if bullets:
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "Key Points", ln=True)
        pdf.set_font("Arial", '', 11)
        for b in bullets:
            safe_b = b.encode('latin-1', 'replace').decode('latin-1')
            pdf.write(8, f"- {safe_b}\n")

    # fpdf2 returns a bytearray from output()
    return bytes(pdf.output())


# ─────────────────────────────────────────────────────────
# READABILITY ANALYTICS
# ─────────────────────────────────────────────────────────

def _count_syllables(word: str) -> int:
    """Estimate syllable count using vowel-group heuristic."""
    word = word.lower().strip()
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    if word.endswith('e'):
        word = word[:-1]
    count = len(re.findall(r'[aeiouy]+', word))
    return max(1, count)


def compute_readability_metrics(text: str) -> dict:
    """Compute Flesch-Kincaid, Gunning Fog, reading ease, and reading time."""
    if not text or len(text) < 50:
        return {}
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 5]
    words = re.findall(r'[A-Za-z]+', text)
    if not sentences or not words:
        return {}
    sc = len(sentences)
    wc = len(words)
    syl = sum(_count_syllables(w) for w in words)
    cmplx = sum(1 for w in words if _count_syllables(w) >= 3)
    asl = wc / max(1, sc)
    aspw = syl / max(1, wc)
    fk = max(0, min(20, 0.39 * asl + 11.8 * aspw - 15.59))
    fog = max(0, min(20, 0.4 * (asl + 100 * (cmplx / max(1, wc)))))
    ease = max(0, min(100, 206.835 - 1.015 * asl - 84.6 * aspw))
    return {
        "fk_grade": round(fk, 1), "fog_index": round(fog, 1),
        "reading_ease": round(ease, 1), "reading_time_min": round(wc / 238, 1),
        "word_count": wc, "sentence_count": sc,
        "avg_sentence_len": round(asl, 1),
        "complex_word_pct": round(100 * cmplx / max(1, wc), 1),
    }


def _grade_label(grade: float) -> str:
    """Convert grade level to human-readable label."""
    if grade < 6:
        return "Elementary"
    if grade < 9:
        return "Middle School"
    if grade < 12:
        return "High School"
    if grade < 15:
        return "College"
    return "Graduate+"


def _ease_label(score: float) -> str:
    """Convert reading ease score to human label."""
    if score >= 80:
        return "Easy"
    if score >= 60:
        return "Standard"
    if score >= 40:
        return "Difficult"
    return "Very Difficult"


# ─────────────────────────────────────────────────────────
# HALLUCINATION / FAITHFULNESS SCANNER
# ─────────────────────────────────────────────────────────

def _jaccard(a: set, b: set) -> float:
    """Jaccard similarity between two sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _bigrams(text: str) -> set:
    """Extract bigram set from text."""
    words = re.findall(r'[a-z]+', text.lower())
    if len(words) < 2:
        return set(words)
    return {f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)}


def compute_faithfulness_scores(summary: str, source_text: str) -> List[dict]:
    """
    Score each summary sentence for faithfulness against the source text.
    Uses weighted unigram + bigram Jaccard similarity.
    Returns list of dicts: [{sentence, score, best_match, status}]
    """
    if not summary or not source_text:
        return []
    sum_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', summary) if len(s.strip()) > 15]
    src_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', source_text) if len(s.strip()) > 15]
    if not sum_sents or not src_sents:
        return []
    src_words = [set(re.findall(r'[a-z]+', s.lower())) for s in src_sents]
    src_bigs = [_bigrams(s) for s in src_sents]
    results = []
    for sent in sum_sents:
        sw = set(re.findall(r'[a-z]+', sent.lower()))
        sb = _bigrams(sent)
        best = 0.0
        best_match = ""
        for idx, (srcw, srcb) in enumerate(zip(src_words, src_bigs)):
            score = 0.5 * _jaccard(sw, srcw) + 0.5 * _jaccard(sb, srcb)
            if score > best:
                best = score
                best_match = src_sents[idx]
        if best >= 0.35:
            status = "faithful"
        elif best >= 0.18:
            status = "partial"
        else:
            status = "hallucination"
        results.append({"sentence": sent, "score": round(best, 3),
                        "best_match": best_match[:200], "status": status})
    return results


# ─────────────────────────────────────────────────────────
# SECTION-AWARE SUMMARIZATION
# ─────────────────────────────────────────────────────────

_SECTION_PATTERNS = [
    (r'\b(?:abstract)\b', 'Abstract', '📋'),
    (r'\b(?:introduction|background)\b', 'Introduction', '📖'),
    (r'\b(?:related\s+work|literature\s+review|prior\s+work)\b', 'Related Work', '📚'),
    (r'\b(?:method(?:ology|s)?|approach|proposed\s+(?:method|system|framework))\b', 'Methodology', '⚙️'),
    (r'\b(?:experiment(?:s|al)?|evaluation|results?\s+and\s+discussion|results?)\b', 'Results', '📊'),
    (r'\b(?:discussion)\b', 'Discussion', '💭'),
    (r'\b(?:conclusion(?:s)?|summary\s+and|concluding)\b', 'Conclusion', '🎯'),
    (r'\b(?:future\s+work|limitations)\b', 'Future Work', '🔮'),
]


def detect_paper_sections(text: str) -> List[dict]:
    """Detect standard research paper section boundaries using heading heuristics."""
    if not text or len(text) < 200:
        return []
    lines = text.split('\n')
    markers = []
    for li, line in enumerate(lines):
        s = line.strip()
        if not s or len(s) > 80:
            continue
        is_header = len(s.split()) <= 8 and (
            s.isupper() or s.istitle() or re.match(r'^\d+\.?\s+', s))
        if not is_header:
            continue
        for pat, name, icon in _SECTION_PATTERNS:
            if re.search(pat, s, re.IGNORECASE):
                pos = sum(len(lines[i]) + 1 for i in range(li))
                markers.append({"name": name, "icon": icon, "pos": pos})
                break
    # Fallback: try to find sections in continuous text
    if len(markers) < 2:
        for pat, name, icon in _SECTION_PATTERNS:
            for m in re.finditer(pat, text, re.IGNORECASE):
                pre = text[max(0, m.start() - 30):m.start()]
                if '\n' in pre or m.start() < 50:
                    markers.append({"name": name, "icon": icon, "pos": m.start()})
                    break
        seen = set()
        unique = []
        for mk in markers:
            if mk["name"] not in seen:
                seen.add(mk["name"])
                unique.append(mk)
        markers = unique
    if len(markers) < 2:
        return []
    markers.sort(key=lambda x: x["pos"])
    sections = []
    for i, mk in enumerate(markers):
        start = mk["pos"]
        end = markers[i + 1]["pos"] if i + 1 < len(markers) else len(text)
        sec_text = text[start:end].strip()
        sec_text = re.sub(r'^[^\n]*\n', '', sec_text, count=1).strip()
        if len(sec_text) > 50:
            sections.append({"name": mk["name"], "icon": mk["icon"], "text": sec_text})
    return sections


def generate_section_summaries(sections: List[dict], model, tokenizer, device: str,
                               performance_mode: str = "Fast") -> List[dict]:
    """Summarize each detected paper section independently."""
    cfg = {
        "Abstract": (30, 80), "Introduction": (40, 120), "Related Work": (40, 100),
        "Methodology": (50, 140), "Results": (50, 140), "Discussion": (40, 120),
        "Conclusion": (30, 80), "Future Work": (20, 60),
    }
    results = []
    for sec in sections:
        mn, mx = cfg.get(sec["name"], (40, 120))
        s = summarize_text(sec["text"], model, tokenizer, device,
                           max_length=mx, min_length=mn, performance_mode=performance_mode)
        if s:
            results.append({"name": sec["name"], "icon": sec["icon"],
                            "summary": s, "original_length": len(sec["text"])})
    return results


# ─────────────────────────────────────────────────────────
# ATTENTION HEATMAP VISUALIZATION
# ─────────────────────────────────────────────────────────

def generate_attention_heatmap_image(text: str, summary: str,
                                     model, tokenizer, device: str) -> Optional[bytes]:
    """
    Generate a cross-attention heatmap by running a forward pass with the
    already-generated summary as decoder input. Shows which source tokens
    the Transformer attended to for each summary token.

    This exposes the inner workings of the attention mechanism — something
    no commercial AI chatbot offers.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np
    except ImportError:
        return None

    processed = preprocess_text(text)[:2000]
    if len(processed) < 100 or not summary:
        return None

    # Encode source text (limit to 512 tokens for memory)
    enc = tokenizer(processed, return_tensors="pt", max_length=512, truncation=True)
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)

    # Encode the already-generated summary
    sum_enc = tokenizer(summary, return_tensors="pt", max_length=128, truncation=True)
    summary_ids = sum_enc["input_ids"].to(device)

    # Shift right for decoder input (standard encoder-decoder convention)
    dec_start = model.config.decoder_start_token_id or 2
    decoder_ids = summary_ids.new_zeros(summary_ids.shape)
    decoder_ids[:, 1:] = summary_ids[:, :-1].clone()
    decoder_ids[:, 0] = dec_start

    try:
        # Forward pass with attention output (NOT generation — just inference)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask,
                        decoder_input_ids=decoder_ids, output_attentions=True)
        cross = out.cross_attentions
        if not cross:
            return None
        # Average across all layers and heads → (tgt_len, src_len)
        attn = torch.stack(cross).mean(0).squeeze(0).mean(0).cpu().numpy()
    except Exception:
        return None

    # Normalize each row to [0,1]
    rm = attn.max(axis=1, keepdims=True)
    rm[rm == 0] = 1
    attn = attn / rm

    # Build token labels for display
    def clean(t):
        t = t.replace('Ġ', '').replace('▁', '').strip()
        return '' if t in ('<s>', '</s>', '<pad>', '<mask>') else t

    src_raw = [clean(t) for t in tokenizer.convert_ids_to_tokens(input_ids[0].cpu())]
    gen_raw = [clean(t) for t in tokenizer.convert_ids_to_tokens(decoder_ids[0].cpu())]

    # Filter out empty tokens
    sv = [(i, l) for i, l in enumerate(src_raw) if l]
    gv = [(i, l) for i, l in enumerate(gen_raw) if l]
    if len(sv) < 3 or len(gv) < 3:
        return None

    # Subsample for readable display
    ms, mg = 55, 35
    if len(sv) > ms:
        step = max(1, len(sv) // ms)
        sv = sv[::step][:ms]
    gv = gv[:mg]

    si = [i for i, _ in sv]
    gi = [i for i, _ in gv]
    sl = [l for _, l in sv]
    gl = [l for _, l in gv]
    am = attn[np.ix_(gi, si)] if gi and si else attn

    # ── Render with Pillow ──
    cell = 16
    ml, mt, mr, mb = 120, 100, 30, 45
    nc, nr = len(sl), len(gl)
    w = max(560, ml + nc * cell + mr)
    h = max(340, mt + nr * cell + mb)

    img = Image.new("RGB", (w, h), (5, 13, 22))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        draw.line([(0, y), (w, y)], fill=(int(4 + 4 * t), int(12 + 10 * t), int(22 + 16 * t)))

    try:
        ft = ImageFont.truetype("arialbd.ttf", 24)
        fs = ImageFont.truetype("arial.ttf", 13)
        fl = ImageFont.truetype("arial.ttf", 9)
    except Exception:
        ft = fs = fl = ImageFont.load_default()

    draw.text((22, 14), "Cross-Attention Heatmap", fill=(176, 237, 255), font=ft)
    draw.text((22, 44), "Source tokens (columns) vs Generated tokens (rows)",
              fill=(121, 169, 201), font=fs)
    draw.text((22, 62), "Brighter = the model paid more attention to that source token",
              fill=(100, 145, 175), font=fs)

    # Draw heatmap cells with cyan-to-gold colour ramp
    for r in range(min(nr, am.shape[0])):
        for c in range(min(nc, am.shape[1])):
            v = float(am[r][c])
            if v < 0.3:
                cr, cg, cb = int(6 + 15 * v * 3.3), int(18 + 55 * v * 3.3), int(42 + 90 * v * 3.3)
            elif v < 0.6:
                t2 = (v - 0.3) / 0.3
                cr, cg, cb = int(21), int(73 + 128 * t2), int(132 + 60 * t2)
            else:
                t2 = (v - 0.6) / 0.4
                cr, cg, cb = int(21 + 221 * t2), int(201 + 52 * t2), int(192 - 114 * t2)
            x0, y0 = ml + c * cell, mt + r * cell
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=(cr, cg, cb))

    # Source token labels (top)
    for c, lb in enumerate(sl[:nc]):
        draw.text((ml + c * cell + 1, mt - 12), lb[:5], fill=(130, 180, 210), font=fl)
    # Generated token labels (left)
    for r, lb in enumerate(gl[:nr]):
        draw.text((2, mt + r * cell + 2), lb[:14], fill=(130, 180, 210), font=fl)

    # Legend bar
    ly = h - mb + 8
    draw.text((ml, ly), "Low", fill=(80, 130, 170), font=fl)
    for i in range(80):
        t = i / 80
        draw.rectangle(
            [ml + 25 + i * 2, ly, ml + 26 + i * 2, ly + 10],
            fill=(int(6 + 236 * t), int(18 + 235 * t * (1 - t * 0.1)), int(42 + 170 * (1 - t)))
        )
    draw.text((ml + 190, ly), "High", fill=(242, 253, 78), font=fl)

    # Frame border
    draw.rectangle([2, 2, w - 3, h - 3], outline=(52, 184, 255), width=1)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

# ─────────────────────────────────────────────────────────
# RENDER HELPERS
# ─────────────────────────────────────────────────────────

def render_readability_comparison(orig_metrics: dict, summ_metrics: dict):
    """Render side-by-side readability comparison cards."""
    if not orig_metrics or not summ_metrics:
        st.info("Insufficient text for readability analysis.")
        return

    def card_html(title, m):
        return f"""<div class="read-card">
<div class="read-card-title">{title}</div>
<div class="read-row"><span class="read-lbl">Grade Level</span><span class="read-val">{m['fk_grade']} ({_grade_label(m['fk_grade'])})</span></div>
<div class="read-row"><span class="read-lbl">Fog Index</span><span class="read-val">{m['fog_index']}</span></div>
<div class="read-row"><span class="read-lbl">Reading Ease</span><span class="read-val">{m['reading_ease']} ({_ease_label(m['reading_ease'])})</span></div>
<div class="read-row"><span class="read-lbl">Avg Sentence</span><span class="read-val">{m['avg_sentence_len']} words</span></div>
<div class="read-row"><span class="read-lbl">Complex Words</span><span class="read-val">{m['complex_word_pct']}%</span></div>
<div class="read-row"><span class="read-lbl">Reading Time</span><span class="read-val">{m['reading_time_min']} min</span></div>
</div>"""

    grade_drop = orig_metrics['fk_grade'] - summ_metrics['fk_grade']
    time_saved = orig_metrics['reading_time_min'] - summ_metrics['reading_time_min']

    st.markdown(f"""<div class="read-grid">
{card_html("📜 Original Text", orig_metrics)}
{card_html("🤖 AI Summary", summ_metrics)}
</div>
<div class="read-improve">
<div class="read-improve-val">{grade_drop:+.1f} grade levels</div>
<div class="read-improve-lbl">Readability improvement &middot; Saved {time_saved:.1f} min reading time</div>
</div>""", unsafe_allow_html=True)


def render_faithfulness_report(results: List[dict]):
    """Render faithfulness scanner results with per-sentence grounding indicators."""
    if not results:
        st.info("No sentences to analyze.")
        return

    avg_score = sum(r['score'] for r in results) / len(results)
    faithful_count = sum(1 for r in results if r['status'] == 'faithful')
    total = len(results)

    status_map = {
        'faithful': ('f-ok', '🟢'),
        'partial': ('f-warn', '🟡'),
        'hallucination': ('f-bad', '🔴'),
    }

    verdict = "🛡️ Summary appears well-grounded in the source text." if avg_score >= 0.3 else \
              "⚠️ Some claims may not be directly supported by the source."

    st.markdown(f"""<div class="faith-banner">
<div>
<div class="faith-big">{avg_score:.0%}</div>
<div class="faith-lbl">Overall Faithfulness</div>
</div>
<div style="flex:1; font-size:0.88rem; color:var(--text-muted); line-height:1.6;">
{faithful_count}/{total} sentences are well-grounded in the source text.<br>
{verdict}
</div>
</div>""", unsafe_allow_html=True)

    rows_html = ""
    for r in results:
        cls, emoji = status_map.get(r['status'], ('f-warn', '🟡'))
        rows_html += f"""<div class="faith-row">
<div class="faith-ind {cls}"></div>
<div class="faith-text">{html.escape(r['sentence'])}</div>
<div class="faith-score-tag">{r['score']:.0%}</div>
</div>"""

    st.markdown(f'<div class="glass-card" style="padding:0.8rem 1.2rem;">{rows_html}</div>',
                unsafe_allow_html=True)

    with st.expander("📋 View source evidence for each sentence"):
        for i, r in enumerate(results):
            _, emj = status_map.get(r['status'], ('', '🟡'))
            st.markdown(f"**{emj} Sentence {i + 1}** (score: {r['score']:.0%})")
            st.caption(f"Best matching source: _{r['best_match']}_")

def render_hero():
    """Render the hero / title section."""
    st.markdown("""
    <div class="hero-shell">
        <div class="hero-kicker">AI Research Workbench</div>
        <h1 class="hero-title">ResearchParse Command Deck</h1>
        <p class="hero-subtitle">
            Transform long papers into clear, decision-ready insights with a layered AI pipeline built for
            fast reading, deep comparison, and grounded follow-up questions.
        </p>
        <div class="signal-strip">
            <span class="signal-pill">Transformer Summarization</span>
            <span class="signal-pill">Token-Aware Chunking</span>
            <span class="signal-pill">Quality Modes</span>
            <span class="signal-pill">Q&A over Paper Context</span>
        </div>
    </div>

    <div class="workflow-grid">
        <div class="workflow-step">
            <div class="step-index">Step 01</div>
            <div class="step-title">Ingest Paper</div>
            <div class="step-sub">Upload PDF or paste raw text from abstract to conclusion.</div>
        </div>
        <div class="workflow-step">
            <div class="step-index">Step 02</div>
            <div class="step-title">Generate Layers</div>
            <div class="step-sub">Produce paragraph summary, bullets, keywords, and simplified view.</div>
        </div>
        <div class="workflow-step">
            <div class="step-index">Step 03</div>
            <div class="step-title">Validate Signal</div>
            <div class="step-sub">Review ROUGE, compression, and side-by-side fidelity checks.</div>
        </div>
        <div class="workflow-step">
            <div class="step-index">Step 04</div>
            <div class="step-title">Interrogate Context</div>
            <div class="step-sub">Ask natural questions and retrieve span-grounded answers.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_section(icon: str, title: str):
    st.markdown(f"""
    <div class="section-header">{icon}&nbsp;{title}</div>
    """, unsafe_allow_html=True)


def render_metric_grid(original_len, summary_len, compression, word_count):
    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="m-label">Original Length</div>
            <div class="m-value">{original_len:,}</div>
            <div style="font-size:0.72rem;color:#8892b0;margin-top:0.2rem;">characters</div>
        </div>
        <div class="metric-card">
            <div class="m-label">Summary Length</div>
            <div class="m-value">{summary_len:,}</div>
            <div style="font-size:0.72rem;color:#8892b0;margin-top:0.2rem;">characters</div>
        </div>
        <div class="metric-card">
            <div class="m-label">Compression</div>
            <div class="m-value">{compression:.1f}%</div>
            <div style="font-size:0.72rem;color:#8892b0;margin-top:0.2rem;">reduced</div>
        </div>
        <div class="metric-card">
            <div class="m-label">Summary Words</div>
            <div class="m-value">{word_count}</div>
            <div style="font-size:0.72rem;color:#8892b0;margin-top:0.2rem;">words</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_rouge_grid(rouge: dict):
    cards_html = ""
    for metric, score in rouge.items():
        cards_html += f"""
        <div class="rouge-card">
            <div class="r-label">{metric} (F1)</div>
            <div class="r-value">{score:.4f}</div>
        </div>"""
    st.markdown(f'<div class="rouge-grid">{cards_html}</div>', unsafe_allow_html=True)


def render_keyword_pills(keywords: List[str]):
    pills = " ".join([f'<span class="kw-pill">🏷 {kw.title()}</span>' for kw in keywords])
    st.markdown(f'<div style="margin:0.5rem 0;">{pills}</div>', unsafe_allow_html=True)


def render_bullet_points(bullets: List[str]):
    items_html = ""
    for bullet in bullets:
        items_html += f"""
        <div class="bullet-item">
            <div class="bullet-dot"></div>
            <span>{bullet}</span>
        </div>"""
    st.markdown(f'<div class="glass-card" style="padding:1rem 1.4rem;">{items_html}</div>',
                unsafe_allow_html=True)


def render_readability_comparison(orig_metrics: dict, summ_metrics: dict):
    """Render side-by-side readability comparison cards."""
    if not orig_metrics or not summ_metrics:
        st.info("Insufficient text for readability analysis.")
        return

    def card_html(title, m):
        return f"""
        <div class="read-card">
            <div class="read-card-title">{title}</div>
            <div class="read-row"><span class="read-lbl">Grade Level</span><span class="read-val">{m['fk_grade']} ({_grade_label(m['fk_grade'])})</span></div>
            <div class="read-row"><span class="read-lbl">Fog Index</span><span class="read-val">{m['fog_index']}</span></div>
            <div class="read-row"><span class="read-lbl">Reading Ease</span><span class="read-val">{m['reading_ease']} ({_ease_label(m['reading_ease'])})</span></div>
            <div class="read-row"><span class="read-lbl">Avg Sentence</span><span class="read-val">{m['avg_sentence_len']} words</span></div>
            <div class="read-row"><span class="read-lbl">Complex Words</span><span class="read-val">{m['complex_word_pct']}%</span></div>
            <div class="read-row"><span class="read-lbl">Reading Time</span><span class="read-val">{m['reading_time_min']} min</span></div>
        </div>"""

    grade_drop = orig_metrics['fk_grade'] - summ_metrics['fk_grade']
    time_saved = orig_metrics['reading_time_min'] - summ_metrics['reading_time_min']

    st.markdown(f"""
    <div class="read-grid">
        {card_html("📜 Original Text", orig_metrics)}
        {card_html("🤖 AI Summary", summ_metrics)}
    </div>
    <div class="read-improve">
        <div class="read-improve-val">{grade_drop:+.1f} grade levels</div>
        <div class="read-improve-lbl">Readability improvement · Saved {time_saved:.1f} min reading time</div>
    </div>
    """, unsafe_allow_html=True)


def render_faithfulness_report(results: List[dict]):
    """Render faithfulness scanner results with per-sentence grounding indicators."""
    if not results:
        st.info("No sentences to analyze.")
        return

    avg_score = sum(r['score'] for r in results) / len(results)
    faithful_count = sum(1 for r in results if r['status'] == 'faithful')
    total = len(results)

    status_map = {
        'faithful': ('f-ok', '🟢'),
        'partial': ('f-warn', '🟡'),
        'hallucination': ('f-bad', '🔴'),
    }

    verdict = "🛡️ Summary appears well-grounded in the source text." if avg_score >= 0.3 else \
              "⚠️ Some claims may not be directly supported by the source."

    st.markdown(f"""
    <div class="faith-banner">
        <div>
            <div class="faith-big">{avg_score:.0%}</div>
            <div class="faith-lbl">Overall Faithfulness</div>
        </div>
        <div style="flex:1; font-size:0.88rem; color:var(--text-muted); line-height:1.6;">
            {faithful_count}/{total} sentences are well-grounded in the source text.<br>
            {verdict}
        </div>
    </div>
    """, unsafe_allow_html=True)

    rows_html = ""
    for r in results:
        cls, emoji = status_map.get(r['status'], ('f-warn', '🟡'))
        rows_html += f"""
        <div class="faith-row">
            <div class="faith-ind {cls}"></div>
            <div class="faith-text">{escape(r['sentence'])}</div>
            <div class="faith-score-tag">{r['score']:.0%}</div>
        </div>"""

    st.markdown(f'<div class="glass-card" style="padding:0.8rem 1.2rem;">{rows_html}</div>',
                unsafe_allow_html=True)

    with st.expander("📋 View source evidence for each sentence"):
        for i, r in enumerate(results):
            _, emj = status_map.get(r['status'], ('', '🟡'))
            st.markdown(f"**{emj} Sentence {i + 1}** (score: {r['score']:.0%})")
            st.caption(f"Best matching source: _{r['best_match']}_")


# ─────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────

def main():
    """Main app run function"""

    # ── Hero ────────────────────────────────────────────
    render_hero()

    # ── Load Model ──────────────────────────────────────
    with st.spinner("🔄 Loading AI model… (first run may take a minute)"):
        model, tokenizer, device, qa_pipeline = load_model()

    # ── Sidebar ──────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        st.markdown("---")

        device_label = "🟢 GPU (CUDA)" if device == "cuda" else "🔵 CPU"
        st.success(f"Model loaded · {device_label}")

        st.markdown("### 📏 Summary Length")
        summary_length = st.select_slider(
            "Length",
            options=["Short", "Medium", "Long"],
            value="Medium",
            help="Controls the length of generated summary",
            label_visibility="collapsed",
        )
        min_len, max_len = LENGTH_CONFIG[summary_length]

        st.markdown("### ⚡ Speed vs Quality")
        performance_mode = st.select_slider(
            "Mode",
            options=["Fast", "Balanced", "Quality"],
            value="Fast",
            help="Fast mode returns results quickest. Balanced/Quality can take longer.",
            label_visibility="collapsed",
        )

        st.markdown("### 🗂 Output Formats")
        summary_type = st.multiselect(
            "Formats",
            ["Paragraph Summary", "Bullet Points", "Keywords Extraction",
             "Simplified Explanation", "Side-by-Side Comparison", "Concept Map (Diffusion)",
             "Attention Heatmap", "Section-Wise Summary", "Jargon Glossary", "Audio Podcast"],
            default=["Paragraph Summary", "Bullet Points", "Keywords Extraction"],
            help="Choose how you want the summary displayed",
            label_visibility="collapsed",
        )

        show_rouge = st.checkbox("📊 Show ROUGE Evaluation", value=False,
                                 help="Compute ROUGE scores to evaluate summary quality")

        st.markdown("---")
        st.markdown("### 📥 Input Method")
        input_method = st.radio(
            "Input",
            ["Upload PDF", "Paste Text", "Upload 3-5 Related PDFs"],
            help="Select how you want to provide the research paper",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### 📚 About the Model")
        st.markdown("""
<div style="font-size:0.84rem; color:#8892b0; line-height:1.8;">
<b style="color:#a5b4fc;">Model:</b> BART-large-CNN<br>
<b style="color:#a5b4fc;">Arch:</b> Encoder-Decoder Transformer<br>
<b style="color:#a5b4fc;">Task:</b> Abstractive Summarization<br>
<b style="color:#a5b4fc;">Data:</b> CNN/DailyMail (300k+ articles)<br>
<b style="color:#a5b4fc;">Params:</b> 406 million
</div>
        """, unsafe_allow_html=True)

    # ── Input Section ────────────────────────────────────
    st.markdown("---")
    input_text = None
    multi_pdf_files = []

    if input_method == "Upload PDF":
        render_section("📄", "Upload Research Paper (PDF)")
        uploaded_file = st.file_uploader(
            "Drop your PDF here",
            type="pdf",
            help="Upload a PDF file containing the research paper",
            label_visibility="collapsed",
        )

        if uploaded_file:
            with st.spinner("📖 Extracting text from PDF…"):
                input_text = extract_text_from_pdf(uploaded_file)

                if input_text:
                    st.success(f"✅ Extracted **{len(input_text):,} characters** "
                               f"({len(input_text.split()):,} words) from PDF")

                    with st.expander("📖 Preview extracted text"):
                        preview_length = min(2000, len(input_text))
                        preview = input_text[:preview_length]
                        if len(input_text) > preview_length:
                            preview += "…"
                        st.markdown(f'<div class="comparison-box" style="max-height:220px;">'
                                    f'{preview}</div>', unsafe_allow_html=True)
    elif input_method == "Upload 3-5 Related PDFs":
        render_section("📚", "Upload 3-5 Related Papers")
        multi_pdf_files = st.file_uploader(
            "Drop 3-5 related PDFs",
            type="pdf",
            accept_multiple_files=True,
            help="Upload between 3 and 5 related papers for comparative synthesis.",
            label_visibility="collapsed",
        )

        if multi_pdf_files:
            file_count = len(multi_pdf_files)
            if file_count < 3 or file_count > 5:
                st.warning(f"Please upload between 3 and 5 files. Currently selected: {file_count}.")
            else:
                st.success(f"✅ Ready for comparative synthesis with {file_count} papers.")
            with st.expander("Selected papers"):
                for idx, file in enumerate(multi_pdf_files, 1):
                    st.markdown(f"{idx}. {file.name}")
    else:
        render_section("✍️", "Paste Research Paper Text")
        input_text = st.text_area(
            "Text",
            height=260,
            placeholder="Paste your research paper text here…\n\nTip: For best results, paste the abstract, introduction, and conclusion sections.",
            help="Paste the text you want to summarize",
            label_visibility="collapsed",
        )

    # Language detection
    if input_method != "Upload 3-5 Related PDFs" and input_text and len(input_text.strip()) > 50:
        lang_code, lang_conf = detect_language(input_text)
        if lang_code != "en" and lang_conf > 0.7:
            st.warning(
                f"⚠️ **Non-English text detected** (language: `{lang_code}`, "
                f"confidence: {lang_conf:.0%}). BART is trained on English text — "
                f"results may be poor. Please translate before summarizing."
            )

    # ── Action Buttons ───────────────────────────────────
    st.markdown("")
    col_btn, col_clear, col_info = st.columns([2, 1, 4])
    with col_btn:
        generate_btn = st.button("✨ Generate Summary", type="primary", use_container_width=True)
    with col_clear:
        clear_btn = st.button("🗑️ Clear", use_container_width=True)
    with col_info:
        st.caption("Generates abstractive summary using the BART-large-CNN transformer model.")

    # Handle clear
    if clear_btn:
        for key in ['summary', 'input_text', 'summary_type', 'generation_time_sec',
                    'performance_mode', 'simplified_cache', 'rouge_scores', 'keywords_cache',
                    'concept_map_png', 'concept_map_cache_key', 'heatmap_cache', 'sections_cache',
                    'readability_cache', 'faith_cache', 'podcast_bytes', 'glossary_cache',
                    'multi_doc_mode', 'multi_doc_result']:
            st.session_state.pop(key, None)
        st.rerun()

    # ── Generate Summary ─────────────────────────────────
    if generate_btn:
        if input_method == "Upload 3-5 Related PDFs":
            if not multi_pdf_files:
                st.warning("⚠️ Upload 3-5 related PDFs to run comparative synthesis.")
            elif len(multi_pdf_files) < 3 or len(multi_pdf_files) > 5:
                st.warning(f"⚠️ Please upload between 3 and 5 files. Selected: {len(multi_pdf_files)}.")
            else:
                with st.spinner("🤖 Summarizing each paper and building comparative synthesis…"):
                    start_time = time.perf_counter()

                    papers = []
                    for idx, file in enumerate(multi_pdf_files):
                        text = extract_text_from_pdf(file)
                        if text and len(text.strip()) >= MIN_INPUT_LENGTH:
                            papers.append({
                                "name": file.name if file.name else f"Paper {idx + 1}",
                                "text": text,
                            })

                    if len(papers) < 3:
                        st.warning("⚠️ At least 3 readable papers are required after extraction.")
                    else:
                        multi_result = synthesize_multi_documents(
                            papers, model, tokenizer, device, performance_mode=performance_mode
                        )
                        elapsed_sec = time.perf_counter() - start_time

                        if not multi_result:
                            st.error("Could not build multi-document synthesis. Try different papers.")
                        else:
                            st.session_state['summary'] = multi_result['synthesis']
                            st.session_state['input_text'] = multi_result['combined_corpus']
                            st.session_state['summary_type'] = summary_type
                            st.session_state['generation_time_sec'] = elapsed_sec
                            st.session_state['performance_mode'] = performance_mode
                            st.session_state['multi_doc_mode'] = True
                            st.session_state['multi_doc_result'] = multi_result
                            st.session_state.pop('simplified_cache', None)
                            st.session_state.pop('rouge_scores', None)
                            st.session_state.pop('keywords_cache', None)
                            st.session_state.pop('concept_map_png', None)
                            st.session_state.pop('concept_map_cache_key', None)
                            st.session_state.pop('heatmap_cache', None)
                            st.session_state.pop('sections_cache', None)
                            st.session_state.pop('readability_cache', None)
                            st.session_state.pop('faith_cache', None)
                            st.session_state.pop('podcast_bytes', None)
                            st.session_state.pop('glossary_cache', None)
        elif not input_text or len(input_text.strip()) < MIN_INPUT_LENGTH:
            st.warning(f"⚠️ Please provide sufficient text (at least {MIN_INPUT_LENGTH} characters).")
        else:
            with st.spinner("🤖 Generating summary with BART transformer…"):
                start_time = time.perf_counter()
                summary = summarize_text(
                    input_text, model, tokenizer, device,
                    max_length=max_len, min_length=min_len,
                    performance_mode=performance_mode
                )
                elapsed_sec = time.perf_counter() - start_time

                if summary:
                    st.session_state['summary'] = summary
                    st.session_state['input_text'] = input_text
                    st.session_state['summary_type'] = summary_type
                    st.session_state['generation_time_sec'] = elapsed_sec
                    st.session_state['performance_mode'] = performance_mode
                    st.session_state['multi_doc_mode'] = False
                    st.session_state.pop('multi_doc_result', None)
                    st.session_state.pop('simplified_cache', None)
                    st.session_state.pop('rouge_scores', None)
                    st.session_state.pop('keywords_cache', None)
                    st.session_state.pop('concept_map_png', None)
                    st.session_state.pop('concept_map_cache_key', None)

    # ── Results ──────────────────────────────────────────
    if 'summary' in st.session_state and st.session_state.get('summary'):
        summary = st.session_state['summary']
        original_text = st.session_state.get('input_text', input_text or "")
        selected_types = st.session_state.get('summary_type', summary_type)
        run_mode = st.session_state.get('performance_mode', performance_mode)
        multi_doc_mode = st.session_state.get('multi_doc_mode', False)
        multi_doc_result = st.session_state.get('multi_doc_result', {}) if multi_doc_mode else {}

        st.markdown("---")

        # Success banner
        generation_time_sec = st.session_state.get('generation_time_sec')
        time_str = f" · ⏱ {generation_time_sec:.1f}s ({run_mode} mode)" if isinstance(generation_time_sec, (int, float)) else ""
        if multi_doc_mode:
            doc_n = len(multi_doc_result.get('documents', []))
            time_str += f" · 📚 {doc_n} papers"
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(6,182,212,0.08));
            border: 1px solid rgba(16,185,129,0.35);
            border-radius: 12px;
            padding: 0.8rem 1.3rem;
            display:flex; align-items:center; gap:0.6rem;
            margin-bottom: 1rem;
        ">
            <span style="font-size:1.3rem;">✅</span>
            <span style="color:#6ee7b7; font-weight:600; font-size:0.97rem;">
                Summary generated successfully{time_str}
            </span>
        </div>
        """, unsafe_allow_html=True)

        # ── Multi-Document Comparative Output ───────────
        if multi_doc_mode:
            render_section("🧩", "Comparative Synthesis")
            synthesis_para = format_summary_paragraphs(summary)
            st.markdown(f'<div class="glass-card"><div class="para-summary">{synthesis_para}</div></div>',
                        unsafe_allow_html=True)

            agreements = multi_doc_result.get('agreements', [])
            conflicts = multi_doc_result.get('conflicts', [])
            unique_points = multi_doc_result.get('unique_points', [])

            render_section("🤝", "Agreement Points")
            if agreements:
                render_bullet_points(agreements)
            else:
                st.info("No strong consensus signals were detected across the uploaded papers.")

            render_section("⚔️", "Conflict Points")
            if conflicts:
                render_bullet_points(conflicts)
            else:
                st.info("No explicit conflicts were detected; papers appear broadly aligned.")

            render_section("🧠", "Unique Contributions")
            if unique_points:
                render_bullet_points(unique_points)
            else:
                st.info("Unique contribution extraction is limited for this set of papers.")

            with st.expander("Paper-wise Evidence Summaries"):
                for idx, doc in enumerate(multi_doc_result.get('documents', []), 1):
                    st.markdown(f"**{idx}. {doc['name']}**")
                    st.markdown(f"- Summary: {doc['summary']}")
                    if doc.get('terms'):
                        st.markdown(f"- Key concepts: {', '.join(doc['terms'][:8])}")

            st.markdown("---")

        # ── Paragraph Summary ────────────────────────────
        if "Paragraph Summary" in selected_types and not multi_doc_mode:
            render_section("📝", "Paragraph Summary")
            formatted_summary = format_summary_paragraphs(summary)
            paragraphs = formatted_summary.split("\n\n")
            para_html = "".join([f"<p>{p}</p>" for p in paragraphs if p.strip()])
            st.markdown(f'<div class="glass-card"><div class="para-summary">{para_html}</div></div>',
                        unsafe_allow_html=True)

        # ── Bullet Points ────────────────────────────────
        if "Bullet Points" in selected_types:
            render_section("🔹", "Key Points")
            bullets = generate_bullet_points(summary)
            if bullets:
                render_bullet_points(bullets)
            else:
                st.info("Summary too short for bullet points.")

        # ── Side-by-Side Comparison ──────────────────────
        if "Side-by-Side Comparison" in selected_types:
            render_section("⚖️", "Original vs Summary")
            col_orig, col_summ = st.columns(2)
            with col_orig:
                st.markdown('<p style="font-weight:600; color:#8892b0; font-size:0.85rem; '
                            'text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.5rem;">'
                            '📜 Original (preview)</p>', unsafe_allow_html=True)
                preview_text = original_text[:3000]
                if len(original_text) > 3000:
                    preview_text += "…"
                st.markdown(f'<div class="comparison-box">{preview_text}</div>',
                            unsafe_allow_html=True)
            with col_summ:
                st.markdown('<p style="font-weight:600; color:#8892b0; font-size:0.85rem; '
                            'text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.5rem;">'
                            '🤖 Generated Summary</p>', unsafe_allow_html=True)
                st.markdown(f'<div class="comparison-box">{summary}</div>',
                            unsafe_allow_html=True)

        # ── Simplified Explanation ───────────────────────
        if "Simplified Explanation" in selected_types:
            render_section("💡", "Simplified Explanation")
            if 'simplified_cache' not in st.session_state:
                with st.spinner("Simplifying…"):
                    simplified = simplify_text(summary, model, tokenizer, device)
                    st.session_state['simplified_cache'] = simplified
            simplified = st.session_state['simplified_cache']
            simplified_para = format_summary_paragraphs(simplified, sentences_per_paragraph=2,
                                                         max_paragraph_chars=300)
            st.markdown(f'<div class="simplified-box">{simplified_para}</div>',
                        unsafe_allow_html=True)

        # ── Keywords ─────────────────────────────────────
        if "Keywords Extraction" in selected_types:
            render_section("🏷️", "Key Phrases")
            if 'keywords_cache' not in st.session_state:
                with st.spinner("Extracting keywords…"):
                    st.session_state['keywords_cache'] = extract_keywords(original_text)
            keywords = st.session_state['keywords_cache']
            if keywords:
                render_keyword_pills(keywords)
            else:
                st.info("Insufficient text for keyword extraction.")

        # ── Attention Heatmap ─────────────────────────────
        if "Attention Heatmap" in selected_types and not multi_doc_mode:
            render_section("🔬", "Attention Heatmap")
            
            if 'heatmap_cache' not in st.session_state:
                with st.spinner("Generating attention heatmap (this may take a moment)…"):
                    heatmap_bytes = generate_attention_heatmap_image(original_text, summary, model, tokenizer, device)
                    st.session_state['heatmap_cache'] = heatmap_bytes
            
            heatmap_bytes = st.session_state.get('heatmap_cache')
            if heatmap_bytes:
                st.image(heatmap_bytes, caption="Cross-Attention Weights: How the model focused on the source text to generate the summary.", use_container_width=True)
            else:
                st.info("Could not generate heatmap. Ensure the input text and summary are valid and Pillow/NumPy are installed.")

        # ── Section-Wise Summary ──────────────────────────
        if "Section-Wise Summary" in selected_types and not multi_doc_mode:
            render_section("🧬", "Section-Wise Summary")
            
            if 'sections_cache' not in st.session_state:
                with st.spinner("Detecting and summarizing sections…"):
                    sections = detect_paper_sections(original_text)
                    if sections:
                        sec_summaries = generate_section_summaries(sections, model, tokenizer, device, performance_mode=run_mode)
                        st.session_state['sections_cache'] = sec_summaries
                    else:
                        st.session_state['sections_cache'] = []
            
            sec_summaries = st.session_state.get('sections_cache', [])
            if sec_summaries:
                for sec in sec_summaries:
                    with st.expander(f"{sec['icon']} {sec['name']}"):
                        st.write(sec['summary'])
            else:
                st.info("Could not reliably detect standard paper sections (Abstract, Introduction, etc.) in the text.")

        # ── Jargon Glossary ───────────────────────────────
        if "Jargon Glossary" in selected_types and not multi_doc_mode:
            render_section("🔤", "Dynamic Jargon Glossary")
            if 'glossary_cache' not in st.session_state:
                with st.spinner("Extracting definitions for complex terminology..."):
                    keywords = st.session_state.get('keywords_cache') or extract_keywords(original_text)
                    st.session_state['keywords_cache'] = keywords
                    glossary = []
                    # Filter for non-common, multi-word or long words
                    for kw in keywords[:8]: 
                        if len(kw) > 4:
                            res = answer_question_from_text(f"What is the definition of {kw}?", original_text, qa_pipeline)
                            # QA pipeline might return the word itself if no def is found. Basic filter:
                            if res and res.get('confidence', 0) > 0.05 and len(res.get('answer','')) > len(kw) + 5:
                                glossary.append({"term": kw, "def": res.get("answer")})
                    st.session_state['glossary_cache'] = glossary
                    
            glossary = st.session_state.get('glossary_cache', [])
            if glossary:
                for item in glossary:
                    st.markdown(f"**{item['term'].title()}**: {item['def']}")
            else:
                st.info("No definitive jargon explanations found in the source text.")

        # ── Audio Podcast ─────────────────────────────────
        if "Audio Podcast" in selected_types:
            render_section("🎙️", "Academic Podcast")
            if 'podcast_bytes' not in st.session_state:
                with st.spinner("Generating TTS script and synthesizing audio (may take 20s)..."):
                    sec_summaries = st.session_state.get('sections_cache')
                    script = generate_podcast_script(summary, sec_summaries)
                    st.session_state['podcast_bytes'] = generate_podcast_audio(script)
            
            p_bytes = st.session_state.get('podcast_bytes')
            if p_bytes:
                st.audio(p_bytes, format="audio/mp3")
                st.download_button(label="⬇️ Download Podcast (.mp3)", data=p_bytes, file_name="academic_podcast.mp3", mime="audio/mp3")
            else:
                st.error("Text-to-Speech generation failed. Ensure gTTS is installed.")

        # ── Diffusion Concept Map ─────────────────────────
        if "Concept Map (Diffusion)" in selected_types:
            render_section("🗺️", "Diffusion Concept Map")

            summary_keywords = extract_keywords(summary, max_keywords=12)
            source_keywords = st.session_state.get('keywords_cache', [])
            concept_keywords = _normalize_keywords(summary_keywords + source_keywords, max_nodes=12)
            if not concept_keywords:
                concept_keywords = _fallback_keywords_from_summary(summary, max_keywords=12)

            cache_signature = hashlib.sha1(
                (summary + "||" + "|".join(concept_keywords)).encode("utf-8")
            ).hexdigest()

            if st.session_state.get('concept_map_cache_key') != cache_signature:
                with st.spinner("Generating concept map image…"):
                    concept_map_png = generate_diffusion_concept_map(summary, concept_keywords)
                    st.session_state['concept_map_png'] = concept_map_png
                    st.session_state['concept_map_cache_key'] = cache_signature

            concept_map_png = st.session_state.get('concept_map_png')
            if concept_map_png:
                st.image(
                    concept_map_png,
                    caption="Keyword-driven concept map for quick comprehension",
                    use_container_width=True,
                )
                st.download_button(
                    label="⬇️ Download Concept Map (.png)",
                    data=concept_map_png,
                    file_name="concept_map.png",
                    mime="image/png",
                    use_container_width=True,
                )
                st.caption("Concepts used: " + ", ".join(concept_keywords[:8]))
            else:
                st.info("Could not render concept map. Install Pillow if needed: `pip install pillow`")

        # ── ROUGE Scores ──────────────────────────────────
        if show_rouge:
            render_section("📊", "ROUGE Evaluation Scores")
            if 'rouge_scores' not in st.session_state:
                with st.spinner("Computing ROUGE scores…"):
                    rouge = compute_rouge_scores(original_text, summary)
                    st.session_state['rouge_scores'] = rouge

            rouge = st.session_state.get('rouge_scores', {})
            if rouge:
                render_rouge_grid(rouge)
                st.caption(
                    "ROUGE measures n-gram overlap between the summary and original text. "
                    "Higher = better. ROUGE-1: unigrams · ROUGE-2: bigrams · ROUGE-L: longest common subsequence."
                )
            else:
                st.info("Install `rouge-score` to enable: `pip install rouge-score`")

        # ── Statistics ────────────────────────────────────
        render_section("📈", "Summary Statistics")
        compression = max(0, (1 - len(summary) / len(original_text)) * 100) if len(original_text) > 0 else 0
        word_count = len(summary.split())
        render_metric_grid(len(original_text), len(summary), compression, word_count)

        # ── Readability Analytics ─────────────────────────
        if not multi_doc_mode:
            render_section("📊", "Readability Analytics")
            if 'readability_cache' not in st.session_state:
                with st.spinner("Computing readability scores…"):
                    orig_metrics = compute_readability_metrics(original_text)
                    summ_metrics = compute_readability_metrics(summary)
                    st.session_state['readability_cache'] = (orig_metrics, summ_metrics)
            
            orig_cache = st.session_state.get('readability_cache')
            if orig_cache:
                orig_metrics, summ_metrics = orig_cache
                if orig_metrics and summ_metrics:
                    render_readability_comparison(orig_metrics, summ_metrics)

        # ── Faithfulness Scanner ──────────────────────────
        if not multi_doc_mode:
            render_section("🛡️", "Faithfulness Scanner")
            if 'faith_cache' not in st.session_state:
                with st.spinner("Scanning for hallucinations…"):
                    faith_results = compute_faithfulness_scores(summary, original_text)
                    st.session_state['faith_cache'] = faith_results
            
            faith_results = st.session_state.get('faith_cache')
            if faith_results:
                render_faithfulness_report(faith_results)

        # ── Export ────────────────────────────────────────
        render_section("📤", "Export Summary")
        rouge = st.session_state.get('rouge_scores', {})
        bullets = generate_bullet_points(summary)
        keywords = st.session_state.get('keywords_cache', [])

        dl_col1, dl_col2 = st.columns(2)

        try:
            pdf_bytes = generate_pdf_report(
                len(original_text), len(summary), compression,
                summary, bullets, rouge, keywords
            )
            with dl_col1:
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name="research_summary.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
        except Exception as e:
            st.error(f"Could not generate PDF: {str(e)}")

        with dl_col2:
            if multi_doc_mode:
                comparative_text = ["Comparative Synthesis", "====================", "", summary, ""]
                agreements = multi_doc_result.get('agreements', [])
                conflicts = multi_doc_result.get('conflicts', [])
                unique_points = multi_doc_result.get('unique_points', [])

                comparative_text.append("Agreement Points")
                comparative_text.append("----------------")
                comparative_text.extend([f"- {item}" for item in agreements] or ["- No strong consensus signals detected."])
                comparative_text.append("")

                comparative_text.append("Conflict Points")
                comparative_text.append("---------------")
                comparative_text.extend([f"- {item}" for item in conflicts] or ["- No explicit conflicts detected."])
                comparative_text.append("")

                comparative_text.append("Unique Contributions")
                comparative_text.append("--------------------")
                comparative_text.extend([f"- {item}" for item in unique_points] or ["- No unique contribution points extracted."])
                comparative_text.append("")

                txt_data = "\n".join(comparative_text).encode("utf-8")
            else:
                txt_data = summary.encode("utf-8")
            st.download_button(
                label="⬇️ Download Summary (.txt)",
                data=txt_data,
                file_name="research_summary.txt",
                mime="text/plain",
                use_container_width=True
            )

        with st.expander("📋 Copy Summary Text"):
            st.code(summary, language=None)

        # ── Active Learning Sandbox ───────────────────────
        render_section("🧠", "Active Learning (Micro-Fine Tuning)")
        st.markdown("<small style='color:gray;'>Submit a better summary to train the internal model later.</small>", unsafe_allow_html=True)
        with st.expander("Correct this Summary (RLHF)"):
            feedback_text = st.text_area("Your corrected gold-standard summary:", value=summary, height=150)
            if st.button("Submit Correction to Dataset"):
                success = ActiveLearningManager.log_feedback(original_text, summary, feedback_text)
                if success:
                    st.success("✅ Correction logged successfully to `feedback_dataset.jsonl`!")
                else:
                    st.error("Failed to log correction.")
            st.caption(f"Total entries collected for fine-tuning: {ActiveLearningManager.get_dataset_stats()}")

        # ── Interactive Q&A ───────────────────────────────
        render_section("💬", "Ask Questions About This Paper")
        st.caption("Using retrieval + DistilBERT QA for more precise, context-aware answers.")

        user_question = st.text_input(
            "Question",
            placeholder="e.g., What dataset was used? What is the main contribution?",
            label_visibility="collapsed"
        )
        if st.button("🔍 Get Answer", use_container_width=False):
            if not user_question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Searching the paper for an answer…"):
                    try:
                        result = answer_question_from_text(user_question, original_text, qa_pipeline)

                        if result:
                            score = float(result.get('confidence', 0.0))
                            answer = escape(result.get('answer', ''))
                            evidence = escape(result.get('evidence', ''))

                            st.markdown(
                                f'<div class="qa-answer-box">'
                                f'<strong style="color:#34d399;">Answer:</strong> {answer}<br>'
                                f'<small style="color:#6ee7b7; opacity:0.7;">Confidence: {score:.0%}</small>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                            if evidence and evidence.lower() != answer.lower():
                                st.caption(f"Evidence: {evidence}")
                        else:
                            st.warning("Couldn't find a confident answer to that question in the text.")
                    except Exception as e:
                        st.error(f"Error finding answer: {str(e)}")

    # ── Footer ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div class="footer-text">
        <span>PaperMind</span> &nbsp;·&nbsp;
        Second Year Engineering Mini-Project &nbsp;·&nbsp;
        Topic: Transformer Models for Text Generation &nbsp;·&nbsp;
        Powered by <span>BART</span> from Hugging Face
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
