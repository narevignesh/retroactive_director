"""
Whisper speech-to-text service with word-level timestamps.
"""
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger("retroactive-director.services.whisper")


class WhisperService:

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
    ) -> Tuple[List[Dict], str]:
        """
        Transcribe audio and return word-level timestamps.

        Returns:
            (words_list, detected_language)
            words_list: list of {id, text, start, end, confidence}
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        from app.config import settings
        if settings.USE_MODAL:
            try:
                logger.info("Routing Whisper transcription to remote GPU worker on Modal...")
                import modal
                with open(audio_path, "rb") as aud_f:
                    audio_bytes = aud_f.read()
                
                f = modal.Function.from_name("mood2-wav2lip", "transcribe_audio")
                res = f.remote(audio_bytes, model_size=settings.WHISPER_MODEL_SIZE)
                words = res["words"]
                detected_language = res["language"]
                
                for word in words:
                    word["speaker"] = "SPEAKER_00"
                
                logger.info(f"Remote Whisper transcription complete: {len(words)} words, language={detected_language}")
                return words, detected_language
            except Exception as e:
                logger.warning(f"Remote Modal Whisper execution failed: {e}. Falling back to local execution...")

        from app.core import model_manager
        model = model_manager.get_whisper()

        logger.info(f"Transcribing: {audio_path.name} ...")
        segments, info = model.transcribe(
            str(audio_path),
            word_timestamps=True,
            language=language,
            vad_filter=True,
        )
        detected_language = info.language

        words = []
        word_id = 1
        for segment in segments:
            for word in (segment.words or []):
                words.append({
                    "id": word_id,
                    "text": word.word.strip(),
                    "start": round(word.start, 3),
                    "end":   round(word.end,   3),
                    "confidence": round(word.probability, 3) if word.probability else 0.9,
                    "speaker": "SPEAKER_00",  # overwritten by diarization
                })
                word_id += 1

        logger.info(f"Transcription complete: {len(words)} words, language={detected_language}")
        return words, detected_language
