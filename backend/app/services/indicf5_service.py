"""
Indic-F5 / F5-TTS voice cloning service.
Uses SWivid/F5-TTS with F5TTS_Base_bigvgan checkpoint.
CPU-compatible, singleton-loaded via model_manager.
"""
import logging
import tempfile
from pathlib import Path
from typing import Optional

import soundfile as sf
import numpy as np

logger = logging.getLogger("retroactive-director.services.indicf5")


class IndicF5Service:
    """
    Wraps the F5-TTS API for zero-shot voice cloning.
    The model is loaded once via model_manager.get_f5tts().
    """

    def synthesize(
        self,
        text: str,
        ref_audio_path: Path,
        output_wav_path: Path,
        ref_text: Optional[str] = None,
        language: str = "en",
        speed: float = 1.0,
    ) -> Path:
        """
        Synthesize `text` in the voice of `ref_audio_path` and write to `output_wav_path`.

        Args:
            text:            The target text to synthesize.
            ref_audio_path:  Path to the speaker reference WAV (3–20s, clean speech).
            output_wav_path: Where to write the output WAV file.
            ref_text:        Transcript of the reference audio. If None, Whisper transcribes it.
            language:        Language code hint (routes to Indic-F5 or CosyVoice).
            speed:           Playback speed multiplier (1.0 = normal).

        Returns:
            Path to the generated WAV file.
        """
        if not ref_audio_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")

        if not text.strip():
            raise ValueError("Synthesis text must not be empty.")

        # Get ref_text via Whisper if not provided
        if not ref_text:
            ref_text = self._transcribe_reference(ref_audio_path)
            logger.info(f"Auto-transcribed ref_text: '{ref_text[:60]}'")

        import re
        # Split target text into sentences for length-limited zero-shot consistency
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) > 1:
            logger.info(f"Splitting synthesis into {len(sentences)} sentence chunks using reference={ref_audio_path.name}")
            temp_wavs = []
            try:
                for idx, sent in enumerate(sentences):
                    temp_part = output_wav_path.parent / f"{output_wav_path.stem}_part_{idx}.wav"
                    self.synthesize(
                        text=sent,
                        ref_audio_path=ref_audio_path,
                        output_wav_path=temp_part,
                        ref_text=ref_text,
                        language=language,
                        speed=speed,
                    )
                    if temp_part.exists():
                        temp_wavs.append(temp_part)
                
                if temp_wavs:
                    data_list = []
                    sr = 24000
                    for tw in temp_wavs:
                        data, samplerate = sf.read(str(tw))
                        sr = samplerate
                        data_list.append(data)
                    
                    concatenated = np.concatenate(data_list, axis=0)
                    sf.write(str(output_wav_path), concatenated, sr)
                    logger.info(f"Successfully concatenated {len(temp_wavs)} segments to {output_wav_path.name}")
                    return output_wav_path
                else:
                    raise RuntimeError("No sub-segments were successfully synthesized.")
            finally:
                for tw in temp_wavs:
                    if tw.exists():
                        try: tw.unlink()
                        except Exception: pass

        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        from app.config import settings
        if settings.USE_MODAL:
            try:
                import modal
                with open(ref_audio_path, "rb") as ref_f:
                    ref_audio_bytes = ref_f.read()
                    
                if language in ["te", "ta", "hi", "kn", "ml", "mr", "gu", "pa", "bn", "as", "or"]:
                    logger.info("Routing F5-TTS execution to remote GPU worker on Modal...")
                    f = modal.Function.from_name("mood2-wav2lip", "generate_f5")
                    output_bytes = f.remote(
                        text=text,
                        ref_text=ref_text,
                        ref_audio_bytes=ref_audio_bytes,
                        speed=speed,
                        language=language
                    )
                else:
                    logger.info("Routing CosyVoice execution to remote GPU worker on Modal...")
                    cosy_prompt_text = ref_text
                    if not cosy_prompt_text.startswith("You are a helpful assistant.<|endofprompt|>"):
                        cosy_prompt_text = "You are a helpful assistant.<|endofprompt|>" + cosy_prompt_text
                        
                    f = modal.Function.from_name("mood2-wav2lip", "generate_cosyvoice")
                    output_bytes = f.remote(
                        text=text,
                        cosy_prompt_text=cosy_prompt_text,
                        ref_audio_bytes=ref_audio_bytes,
                        speed=speed,
                        model_id=settings.COSYVOICE_MODEL_ID
                    )
                    
                with open(output_wav_path, "wb") as out_f:
                    out_f.write(output_bytes)
                logger.info(f"Remote synthesis complete. Audio written to {output_wav_path}")
                return output_wav_path
            except Exception as e:
                logger.warning(f"Remote Modal synthesis failed: {e}. Falling back to local execution...")

        indian_languages = ["te", "ta", "hi", "kn", "ml", "mr", "gu", "pa", "bn", "as", "or"]

        if language in indian_languages:
            # Route to Indic-F5
            from app.core import model_manager
            import torch
            import torchaudio
            import soundfile as sf
            from f5_tts.infer.utils_infer import preprocess_ref_audio_text
            from f5_tts.model.utils import convert_char_to_pinyin

            device = "cpu"  # Keep CPU local execution

            try:
                indic_f5 = model_manager.get_indicf5()
                ema_model = indic_f5["model"]
                vocoder = indic_f5["vocoder"]

                # Preprocess reference audio and text
                ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(
                    str(ref_audio_path), ref_text
                )

                # Load reference audio tensor
                audio, sr = torchaudio.load(ref_audio_processed)
                if audio.shape[0] > 1:
                    audio = torch.mean(audio, dim=0, keepdim=True)

                # Target normalization
                target_rms = 0.1
                rms = torch.sqrt(torch.mean(torch.square(audio)))
                if rms < target_rms:
                    audio = audio * target_rms / rms
                audio = audio.to(device)

                # Prepare text list
                text_list = [ref_text_processed + text]
                final_text_list = convert_char_to_pinyin(text_list)

                # Duration calculation based on character length and language script type
                hop_length = 256
                ref_audio_len = audio.shape[-1] // hop_length
                
                # Check if target text contains Indic characters (Hindi, Telugu, Tamil, etc.)
                is_indian_lang = any(ord(c) >= 0x0900 and ord(c) <= 0x0d7f for c in text)
                if is_indian_lang:
                    frames_per_char = 12.0
                else:
                    frames_per_char = 2.0
                
                ref_text_len = len(ref_text_processed) if len(ref_text_processed) > 0 else 1
                measured_ratio = ref_audio_len / ref_text_len
                
                # If both reference and target texts are in the same script type, adapt to measured ratio
                is_ref_indian = any(ord(c) >= 0x0900 and ord(c) <= 0x0d7f for c in ref_text_processed)
                if is_ref_indian == is_indian_lang:
                    if is_indian_lang:
                        frames_per_char = max(8.0, min(measured_ratio, 16.0))
                    else:
                        frames_per_char = max(1.5, min(measured_ratio, 3.0))
                
                # Adjust for playback speed
                frames_per_char = frames_per_char / speed
                duration = ref_audio_len + int(frames_per_char * len(text))

                # Run diffusion (32 steps for higher quality voice cloning)
                nfe_steps = 32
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

                sf.write(str(output_wav_path), generated_wave, 24000)
                logger.info(f"Indic-F5 synthesis complete → {output_wav_path.name}")
                return output_wav_path

            except Exception as e:
                logger.error(f"Indic-F5 synthesis failed: {e}")
                raise RuntimeError(f"Indic-F5 synthesis failed: {e}") from e

        else:
            # Route to CosyVoice
            from app.core import model_manager
            import torch
            import torchaudio
            import soundfile as sf

            try:
                cosyvoice = model_manager.get_cosyvoice()

                # Prepare prompt text
                cosy_prompt_text = ref_text
                if not cosy_prompt_text.startswith("You are a helpful assistant.<|endofprompt|>"):
                    cosy_prompt_text = "You are a helpful assistant.<|endofprompt|>" + cosy_prompt_text

                logger.info(f"CosyVoice inference starting: text='{text[:60]}' | prompt_text='{cosy_prompt_text[:60]}'")
                
                # Perform zero shot inference
                chunks = []
                for output in cosyvoice.inference_zero_shot(
                    text, cosy_prompt_text, str(ref_audio_path), speed=speed
                ):
                    chunks.append(output['tts_speech'])

                if not chunks:
                    raise RuntimeError("CosyVoice did not generate any speech.")

                full_speech = torch.cat(chunks, dim=1)  # shape (1, num_frames)

                # Resample to 24000Hz if model sample rate is different
                if cosyvoice.sample_rate != 24000:
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=cosyvoice.sample_rate, new_freq=24000
                    )
                    full_speech = resampler(full_speech)

                speech_np = full_speech.squeeze().cpu().numpy()
                sf.write(str(output_wav_path), speech_np, 24000)

                logger.info(f"CosyVoice synthesis complete → {output_wav_path.name}")
                return output_wav_path

            except Exception as e:
                logger.error(f"CosyVoice synthesis failed: {e}")
                raise RuntimeError(f"CosyVoice synthesis failed: {e}") from e

    def _transcribe_reference(self, ref_audio_path: Path) -> str:
        """Use Whisper to transcribe reference audio for F5-TTS conditioning."""
        try:
            from app.core import model_manager
            model = model_manager.get_whisper()
            segments, _ = model.transcribe(str(ref_audio_path), word_timestamps=False)
            text = " ".join(seg.text.strip() for seg in segments)
            return text.strip() or "Reference audio."
        except Exception as e:
            logger.warning(f"Ref audio transcription failed, using fallback: {e}")
            return "Reference audio."

    def get_duration(self, wav_path: Path) -> float:
        """Return duration of a WAV file in seconds."""
        try:
            with sf.SoundFile(str(wav_path)) as f:
                return len(f) / f.samplerate
        except Exception:
            return 0.0
