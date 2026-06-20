"""
Pyannote speaker diarization service.
Assigns speaker labels to Whisper word timestamps.
"""
import logging
from pathlib import Path
from typing import List, Dict

logger = logging.getLogger("retroactive-director.services.pyannote")


class PyannoteService:

    def diarize_and_assign(
        self,
        audio_path: Path,
        words: List[Dict],
    ) -> List[Dict]:
        """
        Run speaker diarization on audio_path and assign speaker labels
        to each word by time overlap.

        Modifies words in-place and returns the updated list.
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        from app.config import settings
        if settings.USE_MODAL and settings.HF_TOKEN:
            try:
                logger.info("Routing Pyannote diarization to remote GPU worker on Modal...")
                import modal
                with open(audio_path, "rb") as aud_f:
                    audio_bytes = aud_f.read()
                
                f = modal.Function.from_name("mood2-wav2lip", "diarize_audio")
                turns_dicts = f.remote(audio_bytes, hf_token=settings.HF_TOKEN, model_name=settings.DIARIZATION_MODEL)
                
                # Assign speaker to each word by best overlap
                for word in words:
                    w_start = word["start"]
                    w_end = word["end"]
                    best_speaker = "SPEAKER_00"
                    best_overlap = 0.0

                    for t in turns_dicts:
                        t_start = t["start"]
                        t_end = t["end"]
                        speaker = t["speaker"]
                        overlap = min(w_end, t_end) - max(w_start, t_start)
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_speaker = speaker

                    word["speaker"] = best_speaker

                speaker_ids = sorted(set(w["speaker"] for w in words))
                logger.info(f"Remote Diarization completed: {len(speaker_ids)} speakers — {speaker_ids}")
                return words
            except Exception as e:
                logger.warning(f"Remote Modal Pyannote execution failed: {e}. Falling back to local execution...")

        from app.core import model_manager
        pipeline = model_manager.get_pyannote()

        logger.info("Running Pyannote speaker diarization ...")
        
        # Preload the audio using soundfile to completely bypass C++ decoder mismatch on Windows
        try:
            import soundfile as sf
            import torch
            logger.info(f"Preloading audio track using soundfile: {audio_path}")
            data, sample_rate = sf.read(str(audio_path))
            
            # Convert NumPy array to PyTorch float32 tensor
            waveform = torch.tensor(data, dtype=torch.float32)
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)  # Shape (1, time)
            else:
                waveform = waveform.t()  # Shape (channels, time)
                
            audio_data = {
                "waveform": waveform,
                "sample_rate": sample_rate
            }
        except Exception as preload_err:
            logger.warning(f"Failed to preload audio with soundfile ({preload_err}). Passing file path directly...")
            audio_data = str(audio_path)

        try:
            diarization = pipeline(audio_data)
        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            return words   # return unchanged; all words keep SPEAKER_00

        # Build a flat list of (start, end, speaker) turns
        turns = [
            (turn.start, turn.end, speaker)
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]

        # Assign speaker to each word by best overlap
        for word in words:
            w_start = word["start"]
            w_end   = word["end"]
            best_speaker = "SPEAKER_00"
            best_overlap = 0.0

            for t_start, t_end, speaker in turns:
                overlap = min(w_end, t_end) - max(w_start, t_start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = speaker

            word["speaker"] = best_speaker

        speaker_ids = sorted(set(w["speaker"] for w in words))
        logger.info(f"Diarization complete: {len(speaker_ids)} speakers — {speaker_ids}")
        return words
