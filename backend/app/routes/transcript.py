"""
Transcript route — runs Whisper + Pyannote and saves the word timeline.
"""
import json
import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.services.whisper_service import WhisperService
from app.services.pyannote_service import PyannoteService
from app.services.reference_service import ReferenceService
from app.utils.audio import group_words_into_sentences
from app.models.schemas import TranscriptResponse

logger = logging.getLogger("retroactive-director.routes.transcript")
router = APIRouter()

whisper_svc  = WhisperService()
pyannote_svc = PyannoteService()
ref_svc      = ReferenceService(ffmpeg_path=settings.FFMPEG_PATH)


@router.post("/transcript/{video_id}", response_model=TranscriptResponse)
async def generate_transcript(video_id: str):
    """
    Run Whisper transcription + Pyannote diarization for a given video_id.
    Saves transcript.json and builds the speaker reference registry.
    Returns word-level timeline with speaker labels and grouped sentences.
    """
    video_dir  = settings.TEMP_DIR / video_id
    audio_path = video_dir / "original_audio.wav"
    transcript_path = video_dir / "transcript.json"

    if not video_dir.exists():
        raise HTTPException(status_code=404, detail="Video workspace not found. Upload video first.")
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio track not found in workspace.")

    try:
        # 1. Whisper transcription
        words, language = whisper_svc.transcribe(audio_path)
        if not words:
            raise ValueError("Transcription returned no words.")

        # 2. Speaker diarization
        try:
            words = pyannote_svc.diarize_and_assign(audio_path, words)
        except Exception as e:
            logger.warning(f"Diarization failed, falling back to single speaker: {e}")

        # 3. Build speaker reference registry (async — runs in background)
        try:
            ref_svc.build_speaker_registry(
                video_id=video_id,
                words=words,
                audio_path=audio_path,
                video_dir=video_dir,
                max_ref_duration=settings.MAX_REF_DURATION,
            )
        except Exception as e:
            logger.warning(f"Speaker registry build failed (non-critical): {e}")

        # 4. Group into sentences
        sentences = group_words_into_sentences(words)

        # 5. Save transcript
        transcript_data = {
            "video_id": video_id,
            "language": language,
            "words": words,
        }
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump(transcript_data, f, indent=2, ensure_ascii=False)

        speaker_ids = sorted(set(w["speaker"] for w in words))
        logger.info(f"Transcript saved: {len(words)} words, {len(sentences)} sentences, {len(speaker_ids)} speakers")

        return TranscriptResponse(
            video_id=video_id,
            language=language,
            words=words,
            sentences=sentences,
            speaker_count=len(speaker_ids),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Transcript generation failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@router.get("/transcript/{video_id}")
async def get_transcript(video_id: str):
    """Return the saved transcript for a video_id."""
    transcript_path = settings.TEMP_DIR / video_id / "transcript.json"
    if not transcript_path.exists():
        raise HTTPException(status_code=404, detail="Transcript not found. Generate it first.")
    with open(transcript_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    sentences = group_words_into_sentences(data.get("words", []))
    data["sentences"] = sentences
    return data
