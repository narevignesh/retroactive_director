"""
FastAPI application entry point for Retroactive Director.
"""
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routes import upload, transcript, editor, speakers, render

# ─── Logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("retroactive-director")

# ─── Startup diagnostic ───────────────────────────────────────────────
try:
    settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    with open(settings.TEMP_DIR / "backend_startup.log", "w") as f:
        f.write("Retroactive Director Backend Started\n")
        f.write(f"Device: {settings.DEVICE}\n")
        f.write(f"HF_TOKEN set: {bool(settings.HF_TOKEN)}\n")
        f.write(f"F5TTS model: {settings.F5TTS_MODEL_TYPE}\n")
except Exception as e:
    logger.error(f"Could not write startup log: {e}")

# ─── FastAPI App ──────────────────────────────────────────────────────
app = FastAPI(
    title="Retroactive Director API",
    description=(
        "Feature 1: AI-powered dialogue replacement — "
        "Indic-F5 zero-shot voice cloning + Wav2Lip lip sync. "
        "100% local, CPU-first, no cloud dependencies."
    ),
    version="2.0.0",
    debug=settings.DEBUG,
)

# ─── CORS ─────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────
app.include_router(upload.router,     prefix="/api",           tags=["Upload"])
app.include_router(transcript.router, prefix="/api",           tags=["Transcript"])
app.include_router(editor.router,     prefix="/api/editor",    tags=["Editor"])
app.include_router(speakers.router,   prefix="/api/speakers",  tags=["Speakers"])
app.include_router(render.router,     prefix="/api",           tags=["Render"])

# ─── Static file serving ──────────────────────────────────────────────
try:
    settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/temp", StaticFiles(directory=str(settings.TEMP_DIR)), name="temp")
    logger.info(f"Static /temp → {settings.TEMP_DIR}")
except Exception as e:
    logger.error(f"Failed to mount /temp: {e}")

try:
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/outputs", StaticFiles(directory=str(settings.OUTPUT_DIR)), name="outputs")
    logger.info(f"Static /outputs → {settings.OUTPUT_DIR}")
except Exception as e:
    logger.error(f"Failed to mount /outputs: {e}")


# ─── Root ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Retroactive Director API",
        "version": "2.0.0",
        "device": settings.DEVICE,
        "voice_engine": "Indic-F5 (F5-TTS)",
        "endpoints": {
            "upload":        "POST /api/upload",
            "transcript":    "POST /api/transcript/{video_id}",
            "edit":          "POST /api/editor/edit",
            "batch_edit":    "POST /api/editor/batch-edit",
            "edit_async":    "POST /api/editor/edit-async",
            "progress":      "GET  /api/editor/progress/{job_id}",
            "speakers":      "GET  /api/speakers/{video_id}",
            "sentences":     "GET  /api/speakers/{video_id}/sentences",
            "upload_ref":    "POST /api/speakers/{video_id}/reference/{speaker_id}",
            "render":        "POST /api/render",
        },
    }
