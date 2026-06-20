"""
Upload route — accepts video files and extracts audio.
"""
import uuid
import logging
import shutil
import json
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import settings
from app.services.ffmpeg_service import FFmpegService
from app.models.schemas import UploadResponse

logger = logging.getLogger("retroactive-director.routes.upload")
router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_FILE_SIZE_MB = 500


@router.post("/upload", response_model=UploadResponse)
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file. Extracts mono WAV audio and assigns a unique video_id.
    Returns workspace paths for downstream processing.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    video_id  = uuid.uuid4().hex[:12]
    video_dir = settings.TEMP_DIR / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    video_path = video_dir / f"original_video{ext}"
    audio_path = video_dir / "original_audio.wav"

    try:
        # Save uploaded file
        with open(video_path, "wb") as f:
            content = await file.read()
            if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
                raise HTTPException(status_code=413, detail=f"File exceeds {MAX_FILE_SIZE_MB} MB limit.")
            f.write(content)

        # Extract audio
        ffmpeg = FFmpegService(settings.FFMPEG_PATH, settings.FFPROBE_PATH)
        ffmpeg.extract_audio(video_path, audio_path, sample_rate=16000)
        duration = ffmpeg.get_duration(video_path)

        if not audio_path.exists():
            raise RuntimeError("Audio extraction failed.")

        # Write meta.json for workspace restoration
        meta = {
            "video_id": video_id,
            "filename": file.filename,
            "duration_seconds": round(duration, 2),
        }
        with open(video_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        logger.info(f"Upload complete: video_id={video_id}, file={file.filename}, dur={duration:.1f}s")

        return UploadResponse(
            video_id=video_id,
            filename=file.filename,
            video_path=str(video_path.relative_to(settings.TEMP_DIR)),
            audio_path=str(audio_path.relative_to(settings.TEMP_DIR)),
            duration_seconds=round(duration, 2),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed")
        shutil.rmtree(video_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.get("/workspace/{video_id}", response_model=UploadResponse)
async def get_workspace(video_id: str):
    """
    Restore workspace by video_id. Returns metadata and folder paths.
    """
    video_dir = settings.TEMP_DIR / video_id
    if not video_dir.exists():
        raise HTTPException(status_code=404, detail="Workspace directory not found.")

    meta_path = video_dir / "meta.json"
    filename = "original_video.mp4"
    duration = 0.0

    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                filename = meta.get("filename", filename)
                duration = meta.get("duration_seconds", duration)
        except Exception as e:
            logger.warning(f"Failed to read meta.json: {e}")

    # Detect video extension
    video_path = None
    for ext in ALLOWED_EXTENSIONS:
        p = video_dir / f"original_video{ext}"
        if p.exists():
            video_path = p
            break

    if not video_path:
        raise HTTPException(status_code=404, detail="Original video file not found in workspace.")

    audio_path = video_dir / "original_audio.wav"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Original audio file not found in workspace.")

    return UploadResponse(
        video_id=video_id,
        filename=filename,
        video_path=str(video_path.relative_to(settings.TEMP_DIR)),
        audio_path=str(audio_path.relative_to(settings.TEMP_DIR)),
        duration_seconds=round(duration, 2),
    )
