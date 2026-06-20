"""
Audio utility functions — sentence grouping, duration, duration matching.
"""
from pathlib import Path
from typing import List, Dict


def group_words_into_sentences(words: List[Dict]) -> List[Dict]:
    """
    Group transcript words into sentence objects using punctuation boundaries.

    Returns:
        List of sentence dicts:
        {id, text, start, end, speaker, word_ids, original_text, edited_text, changed}
    """
    sentences = []
    if not words:
        return sentences

    current_words = []
    sentence_idx = 1

    for w in words:
        current_words.append(w)
        text = w.get("text", "")
        is_end = text.endswith((".", "?", "!"))

        if is_end:
            _flush(current_words, sentences, sentence_idx)
            sentence_idx += 1
            current_words = []

    # Remaining words (no trailing punctuation)
    if current_words:
        _flush(current_words, sentences, sentence_idx)

    return sentences


def _flush(word_list: List[Dict], sentences: List[Dict], idx: int):
    text = " ".join(w.get("text", "") for w in word_list)
    sentences.append({
        "id":            idx,
        "text":          text,
        "start":         round(word_list[0]["start"], 3),
        "end":           round(word_list[-1]["end"], 3),
        "speaker":       word_list[0].get("speaker", "SPEAKER_00"),
        "word_ids":      [w["id"] for w in word_list],
        "start_word_id": word_list[0]["id"],
        "end_word_id":   word_list[-1]["id"],
        "original_text": text,
        "edited_text":   text,
        "changed":       False,
    })


def get_audio_duration(wav_path: Path) -> float:
    """Return duration of a WAV/audio file in seconds using soundfile."""
    try:
        import soundfile as sf
        with sf.SoundFile(str(wav_path)) as f:
            return len(f) / f.samplerate
    except Exception:
        return 0.0


def pad_or_trim_audio(src: Path, out: Path, target_duration: float, ffmpeg_path: str = "ffmpeg") -> Path:
    """
    Pad src with silence or trim to match target_duration exactly.
    Writes result to out.
    """
    import subprocess
    current = get_audio_duration(src)
    out.parent.mkdir(parents=True, exist_ok=True)

    if abs(current - target_duration) < 0.05:
        import shutil
        shutil.copy(str(src), str(out))
        return out

    if current < target_duration:
        # Pad with silence
        pad_dur = target_duration - current
        cmd = [
            ffmpeg_path, "-y",
            "-i", str(src),
            "-af", f"apad=pad_dur={pad_dur:.3f}",
            "-t", f"{target_duration:.4f}",
            str(out),
        ]
    else:
        # Trim
        cmd = [
            ffmpeg_path, "-y",
            "-i", str(src),
            "-t", f"{target_duration:.4f}",
            str(out),
        ]

    import subprocess
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out
