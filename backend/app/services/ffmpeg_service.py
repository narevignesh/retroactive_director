"""
FFmpeg service — video/audio extraction, stitching, and utility operations.
"""
import logging
import subprocess
from pathlib import Path
from typing import Tuple, Optional

logger = logging.getLogger("retroactive-director.services.ffmpeg")


class FFmpegService:

    def __init__(self, ffmpeg_path: str = "ffmpeg", ffprobe_path: str = "ffprobe"):
        self.ffmpeg  = ffmpeg_path
        self.ffprobe = ffprobe_path

    # ─── Audio extraction ───────────────────────────────────────────

    def extract_audio(self, video_path: Path, output_path: Path, sample_rate: int = 16000) -> Path:
        """Extract mono WAV audio from a video file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(sample_rate),
            "-ac", "1",
            str(output_path),
        ]
        self._run(cmd, f"extract_audio({video_path.name})")
        return output_path

    def extract_audio_segment(
        self, audio_path: Path, out_path: Path, start: float, duration: float
    ) -> Path:
        """Extract a time-bounded audio segment."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(audio_path),
            "-ss", f"{start:.4f}",
            "-t",  f"{duration:.4f}",
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            str(out_path),
        ]
        self._run(cmd, f"extract_audio_segment(start={start:.2f})")
        return out_path

    # ─── Video extraction ───────────────────────────────────────────

    def extract_video_segment(
        self, video_path: Path, out_path: Path, start: float, end: float, accurate: bool = True
    ) -> Path:
        """Extract a video segment (no audio)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        duration = end - start
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(video_path),
            "-ss", f"{start:.4f}",
            "-t",  f"{duration:.4f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(out_path),
        ]
        self._run(cmd, f"extract_video_segment(start={start:.2f},dur={duration:.2f})")
        return out_path

    # ─── Metadata ───────────────────────────────────────────────────

    def get_duration(self, path: Path) -> float:
        """Return duration of any media file in seconds."""
        cmd = [
            self.ffprobe, "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            import json
            info = json.loads(result.stdout)
            return float(info["format"]["duration"])
        except Exception as e:
            logger.warning(f"Could not get duration of {path}: {e}")
            return 0.0

    def get_video_dimensions(self, path: Path) -> Tuple[int, int]:
        """Return (width, height) of a video file."""
        cmd = [
            self.ffprobe, "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-select_streams", "v:0",
            str(path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            import json
            info = json.loads(result.stdout)
            stream = info["streams"][0]
            return int(stream["width"]), int(stream["height"])
        except Exception as e:
            logger.warning(f"Could not get dimensions of {path}: {e}")
            return 480, 360

    # ─── Compositing ────────────────────────────────────────────────

    def mux_video_audio(
        self, video_path: Path, audio_path: Path, out_path: Path
    ) -> Path:
        """Combine a video (no audio) with an audio track."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-map", "0:v:0",
            "-map", "1:a:0",
            str(out_path),
        ]
        self._run(cmd, "mux_video_audio")
        return out_path

    def concat_videos(self, parts: list, out_path: Path) -> Path:
        """Concatenate video files (no audio)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        list_file = out_path.parent / "_concat.txt"
        with open(list_file, "w") as f:
            for p in parts:
                f.write(f"file '{Path(p).resolve()}'\n")
        cmd = [
            self.ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(out_path),
        ]
        self._run(cmd, "concat_videos")
        if list_file.exists():
            list_file.unlink()
        return out_path

    def scale_video(self, src: Path, out: Path, width: int, height: int) -> Path:
        """Scale video to exact dimensions."""
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(src),
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(out),
        ]
        self._run(cmd, f"scale_video({width}x{height})")
        return out

    def overlay_video_segment(
        self, base_video: Path, overlay_video: Path, start_time: float, duration: float, out_path: Path
    ) -> Path:
        """Overlay overlay_video on top of base_video starting exactly at start_time."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        filter_complex = (
            f"[1:v]setpts=PTS-STARTPTS+{start_time:.4f}/TB[ov];"
            f"[0:v][ov]overlay=x=0:y=0:enable='between(t,{start_time:.4f},{start_time+duration:.4f})'[outv]"
        )
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(base_video),
            "-i", str(overlay_video),
            "-filter_complex", filter_complex,
            "-map", "[outv]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(out_path),
        ]
        self._run(cmd, f"overlay_video_segment(start={start_time:.2f},dur={duration:.2f})")
        return out_path

    # ─── Internal ───────────────────────────────────────────────────

    def _run(self, cmd: list, label: str = "") -> subprocess.CompletedProcess:
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if result.returncode != 0:
                err = result.stderr.decode(errors="replace")[-500:]
                logger.warning(f"FFmpeg {label} exited {result.returncode}: {err}")
            return result
        except FileNotFoundError:
            raise RuntimeError(
                "ffmpeg not found. Install FFmpeg and ensure it is in your system PATH."
            )
