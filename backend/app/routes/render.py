"""
Render route — final composite render of all edits into one output video.
"""
import json
import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.services.ffmpeg_service import FFmpegService
from app.models.schemas import RenderRequest, RenderResponse

logger = logging.getLogger("retroactive-director.routes.render")
router = APIRouter()

ffmpeg_svc = FFmpegService(settings.FFMPEG_PATH, settings.FFPROBE_PATH)


@router.post("/render", response_model=RenderResponse)
async def render_final(req: RenderRequest):
    """
    Produce the final composite video by merging the corrected audio
    track with the original video, using corrected_audio.wav.
    """
    video_id  = req.video_id
    video_dir = settings.TEMP_DIR / video_id

    if not video_dir.exists():
        raise HTTPException(status_code=404, detail="Video workspace not found.")

    # Audio track: use provided path or fallback to corrected_audio.wav
    if req.audio_path:
        audio_path = Path(req.audio_path)
    else:
        audio_path = video_dir / "corrected_audio.wav"

    if not audio_path.exists():
        # Fall back to original if no edits were made
        audio_path = video_dir / "original_audio.wav"

    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio track not found.")

    # Find original video
    orig_video = None
    for f in video_dir.iterdir():
        if f.name.startswith("original_video") and f.suffix in {".mp4", ".mov", ".avi", ".mkv"}:
            orig_video = f
            break

    if not orig_video:
        raise HTTPException(status_code=404, detail="Original video not found in workspace.")

    try:
        final_name = f"{video_id}_final.mp4"
        final_path = settings.OUTPUT_DIR / final_name

        logger.info(f"Rendering final video: {final_name} ...")
        ffmpeg_svc.mux_video_audio(orig_video, audio_path, final_path)
        duration = ffmpeg_svc.get_duration(final_path)

        logger.info(f"Final render complete: {final_path} ({duration:.1f}s)")
        return RenderResponse(
            video_path=f"outputs/{final_name}",
            duration_seconds=round(duration, 2),
        )

    except Exception as e:
        logger.exception("Final render failed")
        raise HTTPException(status_code=500, detail=f"Render failed: {str(e)}")
