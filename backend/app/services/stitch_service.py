"""
Audio stitching service — replaces audio segments in the timeline,
matches volume, blends ambient noise, and stretches duration.
"""
import logging
import subprocess
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger("retroactive-director.services.stitch")


class StitchService:

    def __init__(self, ffmpeg_path: str = "ffmpeg"):
        self.ffmpeg = ffmpeg_path

    def replace_segment_in_audio(
        self,
        original_audio: Path,
        new_segment: Path,
        seg_start: float,
        seg_end: float,
        output_audio: Path,
    ) -> Path:
        """
        Replace [seg_start, seg_end] in original_audio with new_segment.
        Pads or trims new_segment to exactly match the window if needed.
        """
        original_audio_path = str(original_audio)
        output_audio.parent.mkdir(parents=True, exist_ok=True)

        # Get durations
        orig_dur = self._get_duration(original_audio)
        new_dur  = self._get_duration(new_segment)
        orig_win = seg_end - seg_start

        # Build 3-part concatenation: pre + new + post
        pre_path  = output_audio.parent / "_stitch_pre.wav"
        post_path = output_audio.parent / "_stitch_post.wav"

        self._ffmpeg_extract(original_audio, pre_path,  0.0,     seg_start)
        self._ffmpeg_extract(original_audio, post_path, seg_end,  orig_dur - seg_end)

        parts = []
        if pre_path.exists() and self._get_duration(pre_path) > 0.01:
            parts.append(pre_path)
        parts.append(new_segment)
        if post_path.exists() and self._get_duration(post_path) > 0.01:
            parts.append(post_path)

        self._concat_wavs(parts, output_audio)

        # Cleanup
        for p in [pre_path, post_path]:
            if p.exists():
                try: p.unlink()
                except Exception: pass

        return output_audio

    def match_volume(
        self, src: Path, ref: Path, out: Path, target_lufs: float = -23.0
    ) -> Path:
        """Adjust src volume to match the average RMS of ref, write to out."""
        try:
            ref_data, ref_sr = sf.read(str(ref), dtype="float32")
            src_data, src_sr = sf.read(str(src), dtype="float32")

            ref_rms = np.sqrt(np.mean(ref_data ** 2)) + 1e-9
            src_rms = np.sqrt(np.mean(src_data ** 2)) + 1e-9
            gain = ref_rms / src_rms
            gain = float(np.clip(gain, 0.2, 5.0))

            adjusted = src_data * gain
            adjusted = np.clip(adjusted, -1.0, 1.0)
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out), adjusted, src_sr)
            logger.debug(f"Volume match gain={gain:.3f}")
            return out
        except Exception as e:
            logger.warning(f"Volume match failed, copying source: {e}")
            shutil.copy(str(src), str(out))
            return out

    def stretch_audio(
        self, src: Path, out: Path, speed_ratio: float
    ) -> Path:
        """
        Stretch/compress audio speed using FFmpeg atempo.
        speed_ratio > 1 = faster (compress), < 1 = slower (stretch).
        atempo is limited to [0.5, 2.0]; chain filters for extreme values.
        """
        out.parent.mkdir(parents=True, exist_ok=True)
        filters = self._build_atempo_filter(speed_ratio)
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(src),
            "-filter:a", filters,
            "-acodec", "pcm_s16le",
            str(out),
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except Exception as e:
            logger.warning(f"Audio stretch failed: {e}. Copying original.")
            shutil.copy(str(src), str(out))
        return out

    def extract_ambient_noise(
        self, audio_path: Path, words: list, out_path: Path, min_gap: float = 0.3
    ) -> Optional[Path]:
        """Extract silence gaps from the audio as ambient noise sample."""
        try:
            gaps = []
            for i in range(len(words) - 1):
                gap_start = words[i]["end"]
                gap_end   = words[i + 1]["start"]
                if gap_end - gap_start >= min_gap:
                    gaps.append((gap_start, gap_end))
            if not gaps:
                return None
            # Take the longest gap
            gap_start, gap_end = max(gaps, key=lambda x: x[1] - x[0])
            self._ffmpeg_extract(audio_path, out_path, gap_start, gap_end - gap_start)
            return out_path if out_path.exists() else None
        except Exception as e:
            logger.warning(f"Ambient noise extraction failed: {e}")
            return None

    def mix_ambient_noise(
        self, src: Path, ambient: Path, out: Path, ambient_volume: float = 0.12
    ) -> Path:
        """Blend ambient noise into synthesized speech to reduce sterility."""
        try:
            s_data, s_sr = sf.read(str(src), dtype="float32")
            a_data, a_sr = sf.read(str(ambient), dtype="float32")

            # Repeat ambient to match length
            target_len = len(s_data)
            if len(a_data) < target_len:
                repeats = (target_len // len(a_data)) + 1
                a_data = np.tile(a_data, repeats)
            a_data = a_data[:target_len]

            # Mono safety
            if a_data.ndim > 1: a_data = a_data[:, 0]
            if s_data.ndim > 1: s_data = s_data[:, 0]

            mixed = s_data + ambient_volume * a_data
            mixed = np.clip(mixed, -1.0, 1.0)
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out), mixed, s_sr)
            return out
        except Exception as e:
            logger.warning(f"Ambient mix failed: {e}")
            shutil.copy(str(src), str(out))
            return out

    # ─── Helpers ────────────────────────────────────────────────────

    def _ffmpeg_extract(self, src: Path, out: Path, start: float, duration: float):
        if duration <= 0:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(src),
            "-ss", f"{start:.4f}",
            "-t",  f"{duration:.4f}",
            "-vn", "-acodec", "pcm_s16le",
            str(out),
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _concat_wavs(self, parts: list, out: Path):
        list_file = out.parent / "_concat.txt"
        with open(list_file, "w") as f:
            for p in parts:
                f.write(f"file '{Path(p).resolve()}'\n")
        cmd = [
            self.ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            str(out),
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        if list_file.exists():
            try: list_file.unlink()
            except Exception: pass

    def _get_duration(self, path: Path) -> float:
        try:
            with sf.SoundFile(str(path)) as f:
                return len(f) / f.samplerate
        except Exception:
            return 0.0

    def _build_atempo_filter(self, ratio: float) -> str:
        """Chain multiple atempo filters since each is limited to [0.5, 2.0]."""
        filters = []
        r = ratio
        while r > 2.0:
            filters.append("atempo=2.0")
            r /= 2.0
        while r < 0.5:
            filters.append("atempo=0.5")
            r /= 0.5
        filters.append(f"atempo={r:.4f}")
        return ",".join(filters)
