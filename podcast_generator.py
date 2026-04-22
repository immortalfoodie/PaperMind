import os
from io import BytesIO
import re

def generate_podcast_script(summary: str, sections: list = None) -> str:
    """Builds a conversational academic script."""
    script = "Welcome to Academic Insights. Today we are exploring a new research paper. "
    
    if sections:
        for sec in sections:
            name = sec.get("name", "Section")
            text = sec.get("summary", "")
            if text:
                script += f"In the {name}, the authors highlight that: {text} . "
    else:
        # Fallback to general summary
        script += f"Here is the breakdown: {summary} . "
        
    script += "That concludes our quick brief. Thank you for listening."
    # Clean up standard academic brackets and citations for clean TTS
    script = re.sub(r'\[\d+\]', '', script)
    script = re.sub(r'\([A-Za-z]+ et al\., \d{4}\)', '', script)
    return script

def generate_podcast_audio(script: str) -> bytes:
    """Uses Google TTS to generate the mp3 bytes of the script."""
    try:
        from gtts import gTTS
    except ImportError:
        return b""
        
    try:
        tts = gTTS(text=script, lang='en', slow=False)
        fp = BytesIO()
        tts.write_to_fp(fp)
        return fp.getvalue()
    except Exception as e:
        print(f"Podcast Generation Error: {e}")
        return b""
