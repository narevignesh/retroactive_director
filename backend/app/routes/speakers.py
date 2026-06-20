"""
Speakers route — view and manage the speaker reference registry.
"""
import json
import logging
import shutil
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File

from app.config import settings
from app.utils.audio import group_words_into_sentences

logger = logging.getLogger("retroactive-director.routes.speakers")
router = APIRouter()


@router.get("/{video_id}")
async def get_speakers(video_id: str):
    """Return speaker registry with reference clips and metadata."""
    video_dir = settings.TEMP_DIR / video_id
    registry_path = video_dir / "speaker_map.json"
    transcript_path = video_dir / "transcript.json"

    if not video_dir.exists():
        raise HTTPException(status_code=404, detail="Video workspace not found.")

    registry = {}
    if registry_path.exists():
        with open(registry_path, "r") as f:
            registry = json.load(f)

    # Add sentence counts from transcript
    if transcript_path.exists():
        with open(transcript_path, "r") as f:
            data = json.load(f)
        words = data.get("words", [])
        for spk in registry:
            spk_words = [w for w in words if w.get("speaker") == spk]
            sentences = group_words_into_sentences(spk_words)
            registry[spk]["sentence_count"] = len(sentences)

    return {"video_id": video_id, "speakers": registry}


@router.get("/{video_id}/sentences")
async def get_sentences(video_id: str, speaker: str = None):
    """
    Return grouped sentences for a video, optionally filtered by speaker.
    """
    transcript_path = settings.TEMP_DIR / video_id / "transcript.json"
    if not transcript_path.exists():
        raise HTTPException(status_code=404, detail="Transcript not found.")

    with open(transcript_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    words = data.get("words", [])
    if speaker:
        words = [w for w in words if w.get("speaker") == speaker]

    sentences = group_words_into_sentences(words)
    return {
        "video_id": video_id,
        "speaker_filter": speaker,
        "sentences": sentences,
        "count": len(sentences),
    }


@router.post("/{video_id}/reference/{speaker_id}")
async def upload_custom_reference(
    video_id: str,
    speaker_id: str,
    file: UploadFile = File(...),
):
    """Upload a custom voice reference WAV for a specific speaker."""
    video_dir = settings.TEMP_DIR / video_id
    if not video_dir.exists():
        raise HTTPException(status_code=404, detail="Video workspace not found.")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".wav", ".mp3", ".flac", ".m4a"}:
        raise HTTPException(status_code=400, detail="Only WAV/MP3/FLAC/M4A reference files are supported.")

    ref_dir = video_dir / "refs" / speaker_id
    ref_dir.mkdir(parents=True, exist_ok=True)
    custom_ref = ref_dir / f"custom_ref{ext}"

    with open(custom_ref, "wb") as f:
        content = await file.read()
        f.write(content)

    # Update registry
    registry_path = video_dir / "speaker_map.json"
    registry = {}
    if registry_path.exists():
        with open(registry_path, "r") as f:
            registry = json.load(f)

    spk_entry = registry.setdefault(speaker_id, {"references": [], "best_ref_path": None})

    # Convert to WAV if needed
    best_ref = ref_dir / "best_ref.wav"
    if ext == ".wav":
        shutil.copy(str(custom_ref), str(best_ref))
    else:
        import subprocess
        from app.config import settings as cfg
        subprocess.run(
            [cfg.FFMPEG_PATH, "-y", "-i", str(custom_ref), "-ar", "22050", "-ac", "1", str(best_ref)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    spk_entry["best_ref_path"] = str(best_ref) if best_ref.exists() else str(custom_ref)
    spk_entry["custom_reference"] = str(custom_ref)

    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)

    logger.info(f"Custom reference uploaded for {speaker_id}: {custom_ref.name}")
    return {"speaker_id": speaker_id, "ref_path": str(custom_ref), "best_ref": str(best_ref)}
