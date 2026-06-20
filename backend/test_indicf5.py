import os
import sys
import time
from pathlib import Path
import torch
import numpy as np
import soundfile as sf
import torchaudio
from dotenv import load_dotenv

print("🩹 Step 1: Monkeypatching torchaudio.load...")
def mock_torchaudio_load(filepath, *args, **kwargs):
    data, samplerate = sf.read(str(filepath), dtype='float32')
    if len(data.shape) == 1:
        tensor = torch.from_numpy(data).unsqueeze(0)
    else:
        tensor = torch.from_numpy(data).t()
    return tensor, samplerate

torchaudio.load = mock_torchaudio_load

# Load env file to get HF_TOKEN
load_dotenv(Path(__file__).parent.parent / ".env")
hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    print("❌ HF_TOKEN not found in environment or .env file!")
    sys.exit(1)

# Authenticate with HuggingFace Hub
from huggingface_hub import login, hf_hub_download
print(f"🔑 Step 2: Logging into HuggingFace...")
login(token=hf_token)

# Direct imports from f5_tts package
print("📦 Step 3: Importing f5_tts components...")
try:
    from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text
    from f5_tts.model import DiT
    from f5_tts.model.utils import convert_char_to_pinyin
    from safetensors.torch import load_file
    print("   f5_tts imports successful!")
except Exception as e:
    print(f"❌ Error importing from f5_tts: {e}")
    sys.exit(1)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"💻 Using device: {device}")

# Download weights directly from HF Hub
repo_id = "6Morpheus6/IndicF5"
print(f"🚀 Step 4: Downloading model files from {repo_id}...")
try:
    safetensors_path = hf_hub_download(repo_id, filename="model.safetensors")
    vocab_path = hf_hub_download(repo_id, filename="checkpoints/vocab.txt")
    print(f"   Download complete!\n   - Weights: {safetensors_path}\n   - Vocab: {vocab_path}")
except Exception as e:
    print(f"❌ Error downloading from Hugging Face: {e}")
    sys.exit(1)

# Load model and vocoder directly
print("🚀 Step 5: Loading models directly onto device...")
t_start = time.time()
try:
    # 1. Load Vocoder
    print("   - Loading vocoder (vocos)...")
    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)
    
    # 2. Initialize DiT Model architecture
    print("   - Initializing DiT architecture...")
    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    
    ema_model = load_model(
        model_cls=DiT,
        model_cfg=model_cfg,
        mel_spec_type="vocos",
        vocab_file=vocab_path,
        device=device
    )
    
    # 3. Load State Dict
    print("   - Reading safetensors weight file...")
    state_dict = load_file(safetensors_path, device=device)
    
    # Clean the keys to match the CFM wrapper structure
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        new_k = k
        if new_k.startswith("ema_model._orig_mod."):
            new_k = new_k.replace("ema_model._orig_mod.", "")
        elif new_k.startswith("ema_model."):
            new_k = new_k.replace("ema_model.", "")
        cleaned_state_dict[new_k] = v
        
    # Load state dict
    print("   - Loading cleaned state dict into DiT model...")
    missing, unexpected = ema_model.load_state_dict(cleaned_state_dict, strict=False)
    print(f"     Loading summary:\n      - Missing keys count: {len(missing)}\n      - Unexpected keys count: {len(unexpected)}")
    
    ema_model.eval()
    print(f"✅ Model loading complete in {time.time() - t_start:.2f}s!")
except Exception as e:
    print(f"❌ Error during model instantiation: {e}")
    sys.exit(1)

# Initialize Whisper model
print("🎙️ Step 6: Initializing Whisper for auto-transcription...")
from faster_whisper import WhisperModel
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

# Pre-trimmed 5-second Tamil reference audio path (exists locally)
ref_audio_local = Path(__file__).parent / "app" / "services" / "Indic-F5" / "IndicF5" / "prompts" / "TAM_F_HAPPY_TRIMMED.wav"

if not ref_audio_local.exists():
    print(f"⚠️ Trimmed reference not found at {ref_audio_local}, trying prompts/ directory...")
    prompts_dir = Path(__file__).parent / "app" / "services" / "Indic-F5" / "IndicF5" / "prompts"
    if (prompts_dir / "TAM_F_HAPPY_TRIMMED.wav").exists():
        ref_audio_local = prompts_dir / "TAM_F_HAPPY_TRIMMED.wav"
    else:
        # fallback to untrimmed if trimmed doesn't exist
        ref_audio_local = prompts_dir / "TAM_F_HAPPY_00001.wav"

print(f"   Using reference file: {ref_audio_local}")

# Auto-transcribe the reference audio file
print(f"   [Whisper] Transcribing reference audio...")
segments, _ = whisper_model.transcribe(str(ref_audio_local))
ref_text_orig = " ".join(seg.text.strip() for seg in segments)
print(f"   [Whisper] Reference transcript: '{ref_text_orig}'")

# Preprocess reference audio and text
print("   Preprocessing reference audio...")
ref_audio, ref_text = preprocess_ref_audio_text(str(ref_audio_local), ref_text_orig)
print(f"   Final preprocessed ref text: '{ref_text}'")

# Define target cases (English & Hindi)
test_cases = [
    {
        "lang": "en",
        "name": "English Voice Clone Test",
        "target_text": "Hello! English cloning test is successful and sounds crystal clear."
    },
    {
        "lang": "hi",
        "name": "Hindi Voice Clone Test",
        "target_text": "नमस्कार! हिंदी में आवाज की नकल का परीक्षण अब सफल रहा है।"
    }
]

# Run through the test cases
for case in test_cases:
    print(f"\n🌟 Running Case: {case['name']} ({case['lang']}) 🌟")
    print("   Synthesizing target speech...")
    t_synth = time.time()
    try:
        # Load reference audio tensor
        audio, sr = torchaudio.load(ref_audio)
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        
        # Target normalization
        target_rms = 0.1
        rms = torch.sqrt(torch.mean(torch.square(audio)))
        if rms < target_rms:
            audio = audio * target_rms / rms
        audio = audio.to(device)
        print(f"   - Reference audio duration: {audio.shape[-1] / 24000:.2f} seconds")
        
        # Prepare text list
        text_list = [ref_text + case['target_text']]
        final_text_list = convert_char_to_pinyin(text_list)
        
        # --- CRITICAL FIX FOR DURATION CALCULATION ---
        # F5-TTS uses byte lengths which cause sequence duration mismatches for multi-byte Unicode characters (Tamil/Telugu).
        # We calculate duration using character length (string length) to ensure perfect timing and speed!
        hop_length = 256
        ref_audio_len = audio.shape[-1] // hop_length
        ref_text_len = len(ref_text)
        gen_text_len = len(case['target_text'])
        duration = ref_audio_len + int(ref_audio_len / ref_text_len * gen_text_len)
        print(f"   - Sequence duration steps: {duration} (ref steps: {ref_audio_len}, target char len: {gen_text_len})")
        
        # Run diffusion (32 steps for clean audio)
        nfe_steps = 32
        print(f"   [Diffusion] Running CFM sample with steps={nfe_steps}...")
        with torch.inference_mode():
            generated, _ = ema_model.sample(
                cond=audio,
                text=final_text_list,
                duration=duration,
                steps=nfe_steps,
                cfg_strength=2.0,
                sway_sampling_coef=-1.0,
            )
            
            # Vocoder decoding
            generated = generated.to(torch.float32)
            generated = generated[:, ref_audio_len:, :]
            generated_mel_spec = generated.permute(0, 2, 1)
            generated_wave = vocoder.decode(generated_mel_spec)
            
            if rms < target_rms:
                generated_wave = generated_wave * rms / target_rms
            generated_wave = generated_wave.squeeze().cpu().numpy()
            
        output_file = Path(__file__).parent / f"test_output_{case['lang']}.wav"
        sf.write(str(output_file), generated_wave, samplerate=24000)
        print(f"   ✅ Case complete in {time.time() - t_synth:.2f}s! Saved to {output_file}")
    except Exception as e:
        print(f"   ❌ Error synthesizing case: {e}")
