"""
Wav2Lip lip-sync service — CPU mode.
Gracefully degrades if checkpoint is missing.
"""
import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger("retroactive-director.services.wav2lip")


class Wav2LipService:

    def sync_lips(
        self,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
    ) -> Path:
        """
        Run Wav2Lip face synchronization.
        Falls back to copying video if Wav2Lip unavailable.

        Args:
            video_path:  Input video segment (silent or muted).
            audio_path:  New audio to sync.
            output_path: Where to write the lip-synced output video.

        Returns:
            Path to synced video (or original video on failure).
        """
        from app.config import settings
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if settings.USE_MODAL:
            try:
                logger.info("Routing Wav2Lip execution to remote GPU worker on Modal...")
                import modal
                resize_factor = 1
                with open(video_path, "rb") as vid_f, open(audio_path, "rb") as aud_f:
                    video_bytes = vid_f.read()
                    audio_bytes = aud_f.read()
                f = modal.Function.from_name("mood2-wav2lip", "sync_lips")
                output_bytes = f.remote(video_bytes, audio_bytes, resize_factor)
                with open(output_path, "wb") as out_f:
                    out_f.write(output_bytes)
                logger.info("Remote Wav2Lip sync on Modal complete.")
                return output_path
            except Exception as e:
                logger.warning(f"Remote Modal Wav2Lip execution failed: {e}. Falling back to local execution...")

        ckpt = settings.WAV2LIP_CHECKPOINT_PATH
        wav2lip_dir = settings.WAV2LIP_CODEPATH

        if not ckpt.exists():
            raise FileNotFoundError(f"Wav2Lip checkpoint not found at {ckpt}")

        if not wav2lip_dir.exists():
            raise FileNotFoundError(f"Wav2Lip code dir not found at {wav2lip_dir}")

        inference_script = wav2lip_dir / "inference.py"
        if not inference_script.exists():
            raise FileNotFoundError(f"Wav2Lip inference.py not found at {inference_script}")

        logger.info("Running Wav2Lip face synchronization (CPU) ...")
        from app.services.ffmpeg_service import FFmpegService
        ffmpeg_svc = FFmpegService(settings.FFMPEG_PATH, settings.FFPROBE_PATH)
        
        try:
            w, h = ffmpeg_svc.get_video_dimensions(video_path)
            logger.info(f"Wav2Lip segment resolution: {w}x{h}")
            if h >= 1080:
                resize_factor = 2
            elif h >= 720:
                resize_factor = 2  # Downscale 720p to 360p for CPU performance
            else:
                resize_factor = 1  # Keep lower resolutions original
        except Exception as e:
            logger.warning(f"Failed to auto-detect video dimensions, defaulting resize_factor=2: {e}")
            resize_factor = 2

        import os
        env = os.environ.copy()
        env["PYTHONPATH"] = str(wav2lip_dir)

        # inference.py now outputs a video-only file (no audio mux inside subprocess)
        # We'll mux audio afterwards using FFmpegService for reliable path handling
        raw_output = output_path.parent / "wav2lip_raw.avi"

        try:
            cmd = [
                sys.executable,
                str(inference_script),
                "--checkpoint_path", str(ckpt),
                "--face", str(video_path),
                "--audio", str(audio_path),
                "--outfile", str(raw_output),
                "--resize_factor", str(resize_factor),
                "--wav2lip_batch_size", "16" if settings.DEVICE == "cpu" else "128",
                "--face_det_batch_size", "8" if settings.DEVICE == "cpu" else "16",
                "--face_det_step", "4",
                "--ffmpeg_path", settings.FFMPEG_PATH,
            ]
            result = subprocess.run(
                cmd,
                cwd=str(wav2lip_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=600,
            )
            if result.returncode != 0 or not raw_output.exists():
                err = result.stderr.decode(errors="replace")[-500:]
                stdout_tail = result.stdout.decode(errors="replace")[-300:]
                logger.error(f"Wav2Lip stdout: {stdout_tail}")
                raise RuntimeError(f"Wav2Lip process exited with code {result.returncode}: {err}")

            # Mux the video-only output with audio using FFmpegService
            logger.info("Muxing Wav2Lip video with audio track ...")
            ffmpeg_svc.mux_video_audio(raw_output, audio_path, output_path)

            # Cleanup raw intermediate file
            try:
                raw_output.unlink()
            except Exception:
                pass

            if output_path.exists():
                logger.info("Wav2Lip sync complete.")
                return output_path
            else:
                raise RuntimeError("FFmpeg mux produced no output file.")

        except subprocess.TimeoutExpired as e:
            raise RuntimeError("Wav2Lip execution timed out.") from e
        except Exception as e:
            raise RuntimeError(f"Wav2Lip execution failed: {e}") from e

    def _copy_video(self, src: Path, dst: Path) -> Path:
        import shutil
        shutil.copy(str(src), str(dst))
        return dst
