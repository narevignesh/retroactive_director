import os
import sys
from pathlib import Path
from faster_whisper import WhisperModel

base_dir = Path(__file__).parent / "app" / "services" / "Indic-F5"
wav_1 = base_dir / "1.wav"
wav_2 = base_dir / "2.wav"

print("🚀 Loading Whisper Model...")
model = WhisperModel("base", device="cpu", compute_type="int8")

for name, path in [("1.wav", wav_1), ("2.wav", wav_2)]:
    if not path.exists():
        print(f"❌ {name} not found at {path}")
        continue
    
    print(f"📖 Transcribing {name}...")
    segments, info = model.transcribe(str(path), beam_size=5)
    text = " ".join(seg.text for seg in segments)
    print(f"✅ {name} results:\n - Detected Language: {info.language} (probability: {info.language_probability:.2f})\n - Text: '{text.strip()}'\n")
