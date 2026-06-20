"""
Smart speaker reference extraction service.
Scores candidate speech segments and selects the best reference clips
per speaker, storing results in the video workspace.
"""
import json
import logging
import shutil
import subprocess
import wave
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger("retroactive-director.services.reference")


class ReferenceService:
    """
    Extracts optimal speaker reference audio clips from the transcript timeline.

    Scoring criteria (higher = better reference):
      - Duration (longer = more voice data)
      - Word confidence (cleaner speech)
      - Low noise (estimated by RMS variance between words)
    """

    def __init__(self, ffmpeg_path: str = "ffmpeg"):
        self.ffmpeg_path = ffmpeg_path

    # ─── Public API ─────────────────────────────────────────────────

    def build_speaker_registry(
        self,
        video_id: str,
        words: List[Dict],
        audio_path: Path,
        video_dir: Path,
        max_ref_duration: float = 20.0,
        top_n: int = 3,
    ) -> Dict[str, Any]:
        """
        Build a speaker registry JSON with reference clips for each speaker.
        Saves speaker_map.json to video_dir.

        Returns:
            dict mapping speaker_id → {references: [...], total_duration: float}
        """
        # Group words by speaker
        by_speaker: Dict[str, List[Dict]] = {}
        for w in words:
            spk = w.get("speaker", "SPEAKER_00")
            by_speaker.setdefault(spk, []).append(w)

        registry: Dict[str, Any] = {}

        for speaker_id, spk_words in by_speaker.items():
            logger.info(f"Building references for {speaker_id} ({len(spk_words)} words)")

            # Score contiguous speech segments
            segments = self._words_to_segments(spk_words)
            scored = self._score_segments(segments)

            # Select best segments up to max_ref_duration
            selected = self._select_top_segments(scored, max_ref_duration)

            refs = []
            ref_dir = video_dir / "refs" / speaker_id
            ref_dir.mkdir(parents=True, exist_ok=True)

            for idx, seg in enumerate(selected[:top_n]):
                seg_path = ref_dir / f"ref_{idx}.wav"
                seg_text = seg.get("text", "")
                ok = self._extract_segment(
                    audio_path, seg_path, seg["start"], seg["end"] - seg["start"]
                )
                if ok:
                    dur = self._get_duration(seg_path)
                    refs.append({
                        "path": str(seg_path),
                        "duration": dur,
                        "score": seg.get("score", 0.0),
                        "text": seg_text,
                    })

            # Concatenate all refs into a single best_ref.wav
            best_ref_path = ref_dir / "best_ref.wav"
            if refs:
                if len(refs) == 1:
                    shutil.copy(refs[0]["path"], str(best_ref_path))
                else:
                    self._concat_wavs([Path(r["path"]) for r in refs], best_ref_path)

            total_dur = sum(w.get("end", 0) - w.get("start", 0) for w in spk_words)
            registry[speaker_id] = {
                "references": refs,
                "best_ref_path": str(best_ref_path) if best_ref_path.exists() else None,
                "total_speech_duration": round(total_dur, 3),
                "word_count": len(spk_words),
                "sentence_count": sum(1 for w in spk_words if w["text"].endswith((".", "?", "!"))),
            }

        # Save to disk
        registry_path = video_dir / "speaker_map.json"
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, ensure_ascii=False)

        logger.info(f"Speaker registry saved: {registry_path}")
        return registry

    def get_best_ref(self, speaker_id: str, video_dir: Path) -> Optional[Path]:
        """Return the path to the best reference WAV for a speaker."""
        registry_path = video_dir / "speaker_map.json"
        if not registry_path.exists():
            return None
        try:
            with open(registry_path, "r") as f:
                reg = json.load(f)
            best = reg.get(speaker_id, {}).get("best_ref_path")
            if best and Path(best).exists():
                return Path(best)
        except Exception as e:
            logger.warning(f"Could not load speaker registry: {e}")
        return None

    def harvest_speaker_clips(
        self,
        words: List[Dict],
        exclude_word_ids: List[int],
        speaker: str,
        audio_path: Path,
        video_dir: Path,
        max_duration: float = 20.0,
        output_name: str = "harvested_ref.wav",
    ) -> Optional[Path]:
        """
        Collect speaker reference clips excluding specific word IDs.
        Used during editing to avoid including the word being replaced.
        """
        exclude_set = set(exclude_word_ids)
        eligible_words = [
            w for w in words
            if w.get("speaker") == speaker and w["id"] not in exclude_set
        ]
        if not eligible_words:
            return None

        segments = self._words_to_segments(eligible_words)
        scored = self._score_segments(segments)
        selected = self._select_top_segments(scored, max_duration)

        parts = []
        ref_dir = video_dir / "refs" / speaker
        ref_dir.mkdir(parents=True, exist_ok=True)

        for idx, seg in enumerate(selected):
            part_path = ref_dir / f"harvest_{idx}_{output_name}"
            ok = self._extract_segment(audio_path, part_path, seg["start"], seg["end"] - seg["start"])
            if ok:
                parts.append(part_path)

        if not parts:
            return None

        out_path = ref_dir / output_name
        if len(parts) == 1:
            shutil.copy(str(parts[0]), str(out_path))
        else:
            self._concat_wavs(parts, out_path)

        for p in parts:
            if p.exists() and p != out_path:
                try: p.unlink()
                except Exception: pass

        return out_path if out_path.exists() else None

    # ─── Internal Helpers ───────────────────────────────────────────

    def _words_to_segments(self, words: List[Dict]) -> List[Dict]:
        """Merge contiguous words into speech segments."""
        if not words:
            return []
        segments = []
        current = dict(words[0])
        current["words_in"] = [words[0]]

        for w in words[1:]:
            gap = w["start"] - current["end"]
            if gap < 0.4:   # merge if gap < 400ms
                current["end"] = w["end"]
                current["words_in"].append(w)
            else:
                segments.append(current)
                current = dict(w)
                current["words_in"] = [w]
        segments.append(current)
        return segments

    def _score_segments(self, segments: List[Dict]) -> List[Dict]:
        """Score each segment by duration × avg_confidence."""
        scored = []
        for seg in segments:
            dur = seg["end"] - seg["start"]
            if dur < 0.5:
                continue
            words_in = seg.get("words_in", [])
            avg_conf = np.mean([w.get("confidence", 0.9) for w in words_in]) if words_in else 0.9
            text = " ".join(w["text"] for w in words_in)
            seg["score"] = dur * avg_conf
            seg["text"] = text
            scored.append(seg)
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def _select_top_segments(self, scored: List[Dict], max_duration: float) -> List[Dict]:
        """Select segments greedily until max_duration is reached."""
        selected = []
        collected = 0.0
        for seg in scored:
            dur = seg["end"] - seg["start"]
            if collected + dur > max_duration:
                remaining = max_duration - collected
                if remaining > 0.5:
                    seg = dict(seg)
                    seg["end"] = seg["start"] + remaining
                    selected.append(seg)
                break
            selected.append(seg)
            collected += dur
        return selected

    def _extract_segment(self, audio_path: Path, out_path: Path, start: float, duration: float) -> bool:
        """Extract a WAV segment using FFmpeg."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg_path, "-y",
            "-i", str(audio_path),
            "-ss", f"{start:.3f}",
            "-t",  f"{duration:.3f}",
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            str(out_path),
        ]
        try:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return out_path.exists() and out_path.stat().st_size > 100
        except Exception as e:
            logger.error(f"FFmpeg extract failed: {e}")
            return False

    def _concat_wavs(self, parts: List[Path], out_path: Path) -> bool:
        """Concatenate WAV files via FFmpeg concat demuxer."""
        list_file = out_path.parent / "_concat_list.txt"
        try:
            with open(list_file, "w") as lf:
                for p in parts:
                    lf.write(f"file '{p.resolve()}'\n")
            cmd = [
                self.ffmpeg_path, "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-c", "copy",
                str(out_path),
            ]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            return out_path.exists()
        except Exception as e:
            logger.error(f"WAV concat failed: {e}")
            return False
        finally:
            if list_file.exists():
                try: list_file.unlink()
                except Exception: pass

    def _get_duration(self, wav_path: Path) -> float:
        try:
            with sf.SoundFile(str(wav_path)) as f:
                return len(f) / f.samplerate
        except Exception:
            return 0.0
