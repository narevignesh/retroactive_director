# 🎬 Retroactive Director

**AI Zero-Shot Dialogue Replacement Dashboard**  
100% local, offline-first pipeline that replaces spoken dialogue in videos using **CosyVoice 3.0** (international) and **Indic-F5** (Indian languages) zero-shot voice cloning, **Wav2Lip** face lip-synchronization, and optional **Real-ESRGAN** super-resolution — all running on CPU. No cloud APIs, no re-recording.

---

## 🧠 System Architecture

```mermaid
graph TD
    A["📁 Upload Video (.mp4/.mov/.avi)"] --> B["FastAPI Backend :8000"]
    B --> C["FFmpeg — Extract Audio Track"]
    C --> D["Faster-Whisper — Word-Level ASR"]
    C --> E["Pyannote 3.1 — Speaker Diarization"]
    D & E --> F["Aligned Word Timeline (JSON)"]
    F --> G["Streamlit Transcript Editor :8501"]
    G --> H["Smart Reference Extraction (per speaker)"]
    H --> I{"Language Router"}
    I -->|"Indian (te/ta/hi/kn/ml...)"|J["Indic-F5 — Zero-Shot Voice Clone"]
    I -->|"International (en/zh/ja/ko...)"|K["CosyVoice 3.0 — Zero-Shot Voice Clone"]
    J & K --> L["Volume Match + Ambient Noise Blend"]
    L --> M["Speed Stretch (atempo ±2×)"]
    M --> N["Audio Timeline Replacement"]
    N --> O["Video Segment Extraction"]
    O --> P["Wav2Lip — Face Lip-Sync (CPU)"]
    P --> Q{"Upscale?"}
    Q -->|Yes| R["Real-ESRGAN 4× Super-Resolution"]
    Q -->|No| S["Scale to Original Dimensions"]
    R --> S
    S --> T["FFmpeg Segment Concatenation"]
    T --> U["Final Video + Audio Mux"]
    U --> V["🎬 Rendered Output (.mp4)"]
```

---

## 🤖 Model Stack & Specifications

| # | Model | Task | Repository / Source | Size | Device |
|---|-------|------|---------------------|------|--------|
| 1 | **Faster-Whisper** (`small`) | Word-level speech recognition (ASR) | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | ~460 MB | CPU / CUDA |
| 2 | **Pyannote 3.1** | Speaker diarization & segmentation | [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) | ~500 MB | CPU / CUDA |
| 3 | **CosyVoice 3.0** (`0.5B`) | Zero-shot voice cloning (international) | [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://www.modelscope.cn/models/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | ~1.8 GB | CPU / CUDA |
| 4 | **Indic-F5** (DiT + Vocos) | Zero-shot voice cloning (Indian languages) | [6Morpheus6/IndicF5](https://huggingface.co/6Morpheus6/IndicF5) | ~1.35 GB | CPU / CUDA |
| 5 | **Wav2Lip GAN** | Face lip-synchronization | [Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip) | ~360 MB | CPU |
| 6 | **Real-ESRGAN** (`x4v3`) | Video frame super-resolution (optional) | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | ~65 MB | CPU / CUDA |
| 7 | **FFmpeg** | Audio/video extraction, muxing, stitching | System binary | — | CPU |

### Voice Cloning Engine Routing

The system automatically routes to the correct TTS engine based on the selected language:

| Engine | Languages | Architecture |
|--------|-----------|-------------|
| **CosyVoice 3.0** | English, Chinese, Japanese, Korean, and all non-Indic languages | Qwen2 LLM + Flow Matching + HiFi-GAN vocoder |
| **Indic-F5** | Telugu, Tamil, Hindi, Kannada, Malayalam, Marathi, Gujarati, Punjabi, Bengali, Assamese, Odia | DiT (Diffusion Transformer) + Vocos vocoder |

### Model Loading Details

- **Singleton pattern**: Each model loads exactly once into memory via `model_manager.py` (thread-safe lazy initialization)
- **CosyVoice**: Weights auto-downloaded from ModelScope on first use; cached locally in `backend/models/CosyVoice/`
- **Indic-F5**: Weights auto-downloaded from HuggingFace (`model.safetensors` + `vocab.txt`); cached in `~/.cache/huggingface/`
- **Wav2Lip**: Requires manual checkpoint download (`wav2lip_gan.pth`); lip-sync is disabled if not found
- **Real-ESRGAN**: Weights auto-downloaded from GitHub releases on first upscale request; cached in `backend/models/`
- **Pyannote**: Requires HuggingFace token and accepted model licenses

---

## 📂 Project Structure

```
retroactive_director/
├── .env                         ← HF_TOKEN + config overrides (git-ignored)
├── .env.example                 ← Environment variable template
├── .gitignore
├── requirements.txt             ← All Python dependencies
├── README.md
│
├── backend/
│   ├── app/
│   │   ├── config.py                  ← Settings, device detection, compatibility patches
│   │   ├── main.py                    ← FastAPI entry point (port 8000)
│   │   │
│   │   ├── core/
│   │   │   └── model_manager.py       ← Singleton model loaders (Whisper, Pyannote, CosyVoice,
│   │   │                                 Indic-F5, Wav2Lip)
│   │   ├── models/
│   │   │   └── schemas.py             ← Pydantic request/response schemas
│   │   │
│   │   ├── routes/
│   │   │   ├── upload.py              ← POST /api/upload
│   │   │   ├── transcript.py          ← POST /api/transcript/{video_id}
│   │   │   ├── editor.py             ← POST /api/editor/edit | batch-edit | edit-async
│   │   │   │                            GET  /api/editor/progress/{job_id}
│   │   │   ├── speakers.py            ← GET  /api/speakers/{video_id}
│   │   │   │                            GET  /api/speakers/{video_id}/sentences
│   │   │   │                            POST /api/speakers/{video_id}/reference/{speaker}
│   │   │   └── render.py              ← POST /api/render
│   │   │
│   │   ├── services/
│   │   │   ├── indicf5_service.py       ← Voice synthesis (CosyVoice + Indic-F5 routing)
│   │   │   ├── reference_service.py     ← Smart speaker reference extraction
│   │   │   ├── ffmpeg_service.py        ← Audio/video extraction, muxing, scaling
│   │   │   ├── whisper_service.py       ← Faster-Whisper word-level transcription
│   │   │   ├── pyannote_service.py      ← Speaker diarization
│   │   │   ├── stitch_service.py        ← Audio timeline replacement + ambient blend
│   │   │   ├── wav2lip_service.py       ← Wav2Lip lip-sync orchestrator
│   │   │   ├── upscale_service.py       ← Real-ESRGAN frame-by-frame upscaling
│   │   │   ├── wav2lip/                 ← Wav2Lip inference engine (bundled)
│   │   │   ├── CosyVoice/              ← CosyVoice source code (bundled)
│   │   │   └── Indic-F5/               ← Indic-F5 source code (bundled)
│   │   │
│   │   └── utils/
│   │       └── audio.py                 ← Sentence grouping, duration, pad/trim utilities
│   │
│   ├── models/                ← AI checkpoints (auto-downloaded, not committed)
│   │   ├── wav2lip_gan.pth              ← Wav2Lip weights (manual download)
│   │   ├── CosyVoice/                   ← CosyVoice 3.0 weights (auto-downloaded)
│   │   └── realesr-general-x4v3.pth     ← Real-ESRGAN weights (auto-downloaded)
│   │
│   ├── temp/                  ← Working workspace per video_id (auto-created)
│   └── outputs/               ← Final rendered videos (auto-created)
│
└── frontend/
    └── streamlit_app.py       ← 5-tab Streamlit dashboard (port 8501)
```

---

## 🚀 Installation & Setup

### Prerequisites

| Requirement | Version | Check |
|-------------|---------|-------|
| Python | 3.10+ | `python --version` |
| FFmpeg | 4.0+ (in PATH) | `ffmpeg -version` |
| Git | Any | `git --version` |
| Disk Space | ~8 GB (for all model weights) | — |
| RAM | 16 GB recommended (CPU inference) | — |

### Step 1 — Clone & Virtual Environment

```powershell
cd retroactive_director

# Create virtual environment (or use shared project venv)
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install all dependencies
pip install -r requirements.txt
```

> **GPU users**: Install PyTorch with CUDA *before* `pip install -r requirements.txt`:
> ```powershell
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

### Step 2 — Environment Variables

```powershell
copy .env.example .env
```

Edit `.env` with your HuggingFace token:

```env
HF_TOKEN=hf_yourActualTokenHere
```

> **Required**: Accept the Pyannote model licenses on HuggingFace (one-time):
> - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) — click "Agree and access repository"
> - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) — click "Agree and access repository"

### Step 3 — Download Wav2Lip Checkpoint

Download `wav2lip_gan.pth` from [Wav2Lip Releases](https://github.com/Rudrabha/Wav2Lip) and place it at:

```
retroactive_director/backend/models/wav2lip_gan.pth
```

> All other model weights (CosyVoice, Indic-F5, Real-ESRGAN, Whisper) download **automatically** on first use.

---

## 💻 Running the Application

Open **two terminals** in the `retroactive_director` folder.

### Activate Virtual Environment (both terminals)

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows CMD
venv\Scripts\activate.bat

# Linux / macOS
source venv/bin/activate
```

You should see `(venv)` prefix in your terminal prompt after activation.

### Terminal 1 — FastAPI Backend (Port 8000)

```powershell
(venv) PS> cd backend
(venv) PS> python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Wait for the startup log:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

📖 **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

### Terminal 2 — Streamlit Frontend (Port 8501)

```powershell
(venv) PS> cd frontend
(venv) PS> streamlit run streamlit_app.py --server.port 8501
```

🎬 **Dashboard**: [http://localhost:8501](http://localhost:8501)

---

## 🎮 End-to-End Usage Workflow

### 1. Upload & Transcribe
- Open the dashboard at `http://localhost:8501`
- In the **"📁 Upload & Transcribe"** tab, upload a video file (`.mp4`, `.mov`, `.avi`, `.mkv`)
- Click **"Generate Word Timeline"** — this runs:
  - FFmpeg audio extraction
  - Faster-Whisper word-level ASR
  - Pyannote speaker diarization
  - Auto-harvests speaker voice reference clips

### 2. Review Speakers
- In the **"🔊 Speaker References"** tab, review auto-extracted voice clips per speaker
- Optionally upload custom reference audio for higher cloning quality

### 3. Edit Transcript
- In the **"✏️ Transcript Editor"** tab, you'll see the word-level timeline
- Modify the **"Edited Text"** column for any sentence you want to replace
- Select the target **language** (routes to CosyVoice or Indic-F5 automatically)

### 4. Process Edits
- In the **"⚡ Process Edits"** tab:
  - Use **"Quick Single Edit"** for testing individual replacements
  - Or **"Add to Queue"** and click **"Process All (Batch)"** for multiple edits
  - Optionally enable the **"Real-ESRGAN Upscale"** checkbox for enhanced mouth region quality
- The pipeline runs: Synthesis → Volume Match → Speed Stretch → Audio Replace → Wav2Lip → Stitch

### 5. Render & Download
- In the **"🎬 Final Render"** tab, click **"Render Final Video"**
- Download the completed MP4 with all dialogue replacements applied

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload` | Upload video file, returns `video_id` |
| `POST` | `/api/transcript/{video_id}` | Run Whisper + Pyannote, save transcript |
| `GET` | `/api/transcript/{video_id}` | Retrieve saved transcript JSON |
| `POST` | `/api/editor/edit` | Single sentence replacement (synchronous) |
| `POST` | `/api/editor/batch-edit` | Batch replacements (sequential) |
| `POST` | `/api/editor/edit-async` | Start async edit, returns `job_id` |
| `GET` | `/api/editor/progress/{job_id}` | SSE stream for async edit progress |
| `GET` | `/api/speakers/{video_id}` | Get speaker registry & references |
| `GET` | `/api/speakers/{video_id}/sentences` | Get sentences grouped by speaker |
| `POST` | `/api/speakers/{video_id}/reference/{speaker}` | Upload custom voice reference |
| `POST` | `/api/render` | Final composite render |

### Example: Single Edit Request

```bash
curl -X POST http://localhost:8000/api/editor/edit \
  -H "Content-Type: application/json" \
  -d '{
    "video_id": "9d2214b4fbdf",
    "start_word_id": 1,
    "end_word_id": 23,
    "new_text": "Welcome to our quarterly business review presentation.",
    "language": "en",
    "upscale": false
  }'
```

**Response:**
```json
{
  "video_path": "outputs/9d2214b4fbdf_edit_1_23.mp4",
  "start_word_id": 1,
  "end_word_id": 23,
  "new_text": "Welcome to our quarterly business review presentation.",
  "duration_shift_seconds": 0.087
}
```

---

## 🛠️ CPU Optimization Features

| Feature | Description |
|---------|-------------|
| **Singleton model loaders** | Each model loads once, stays in memory across requests |
| **Thread-safe lazy init** | Models only load when first needed (no wasted startup time) |
| **Adaptive resize** | Wav2Lip auto-downscales 1080p/720p → 360p for CPU performance |
| **Stepped face detection** | Detects faces every Nth frame, interpolates between detections |
| **Graceful face fallback** | Reuses last-known-good bounding box for frames without visible faces |
| **Chunked atempo filters** | Audio stretching handles ratios beyond FFmpeg's 0.5–2.0× limit |
| **Codec fallback chain** | OpenCV VideoWriter tries DIVX → XVID → mp4v → MJPG on Windows |
| **Real-ESRGAN fallback** | Falls back to OpenCV bicubic upscaling if Real-ESRGAN fails |
| **CosyVoice float32 patch** | Converts LLM component to float32 to prevent CPU precision issues |

---

## 🌐 Multi-Speaker & Multi-Language Support

### Speaker Registry
- Auto-extracts reference clips scored by `duration × confidence`
- Stores up to 3 reference clips per speaker
- Supports custom uploaded references (overrides auto-extracted)
- Per-speaker sentence timeline for targeted editing

### Supported Languages

| Language | Engine | Code |
|----------|--------|------|
| English | CosyVoice 3.0 | `en` |
| Telugu | Indic-F5 | `te` |
| Tamil | Indic-F5 | `ta` |
| Hindi | Indic-F5 | `hi` |
| Kannada | Indic-F5 | `kn` |
| Malayalam | Indic-F5 | `ml` |
| Marathi | Indic-F5 | `mr` |
| Gujarati | Indic-F5 | `gu` |
| Punjabi | Indic-F5 | `pa` |
| Bengali | Indic-F5 | `bn` |
| Assamese | Indic-F5 | `as` |
| Odia | Indic-F5 | `or` |

---

## ⚠️ Known Constraints & Notes

- **CPU inference is slow**: CosyVoice ~15× real-time, Indic-F5 ~5–10× real-time on CPU. GPU recommended for production.
- **Wav2Lip** requires manual `wav2lip_gan.pth` download — lip-sync is automatically disabled if not found.
- **Pyannote** requires a HuggingFace account with accepted model licenses (free tier works).
- **First-run downloads**: CosyVoice (~1.8 GB), Indic-F5 (~1.35 GB), Whisper (~460 MB) download automatically on first use. Ensure stable internet.
- **Windows paths**: The system handles Windows paths with spaces (e.g., OneDrive directories) via internal path-safe subprocess handling.
- **Memory**: Running all models simultaneously requires ~10–16 GB RAM on CPU.

---

## 📄 Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | *(required)* | HuggingFace access token for Pyannote |
| `DEVICE` | Auto (`cpu`/`cuda`) | Force device override |
| `USE_MODAL` | `False` | Route to remote GPU workers (disabled) |
| `WHISPER_MODEL_SIZE` | `small` | Whisper model size (`tiny`/`base`/`small`/`medium`/`large`) |
| `WHISPER_COMPUTE_TYPE` | Auto (`int8`/`float16`) | Whisper quantization |
| `F5TTS_CKPT_FILE` | Auto-download | Custom F5-TTS checkpoint path |
| `F5TTS_SPEED` | `1.0` | Voice synthesis speed multiplier |
| `WAV2LIP_CHECKPOINT_PATH` | `backend/models/wav2lip_gan.pth` | Wav2Lip weights path |
| `FFMPEG_PATH` | `ffmpeg` | Path to FFmpeg binary |
| `FFPROBE_PATH` | `ffprobe` | Path to FFprobe binary |

---

## 📝 License

This project is for research and educational purposes. Individual model components have their own licenses:
- Wav2Lip: [License](https://github.com/Rudrabha/Wav2Lip/blob/master/LICENSE)
- CosyVoice: [Apache 2.0](https://github.com/FunAudioLLM/CosyVoice/blob/main/LICENSE)
- Pyannote: [MIT](https://github.com/pyannote/pyannote-audio/blob/develop/LICENSE)
- Real-ESRGAN: [BSD 3-Clause](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)
- Faster-Whisper: [MIT](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE)
