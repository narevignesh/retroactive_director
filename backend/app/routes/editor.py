"""
Editor route — single and batch sentence replacement using Indic-F5.
Includes SSE streaming progress for long-running edits.
"""
import json
import logging
import shutil
import asyncio
import uuid
from pathlib import Path
from typing import Dict, Any, AsyncGenerator

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.config import settings
from app.models.schemas import EditRequest, EditResponse, BatchEditRequest, BatchEditResponse
from app.services.indicf5_service import IndicF5Service
from app.services.reference_service import ReferenceService
from app.services.stitch_service import StitchService
from app.services.ffmpeg_service import FFmpegService
from app.services.wav2lip_service import Wav2LipService
from app.services.upscale_service import UpscaleService
from app.utils.audio import group_words_into_sentences, get_audio_duration, pad_or_trim_audio

logger = logging.getLogger("retroactive-director.routes.editor")
router = APIRouter()

# Service instances (stateless — models are singletons)
f5tts_svc  = IndicF5Service()
ref_svc    = ReferenceService(ffmpeg_path=settings.FFMPEG_PATH)
stitch_svc = StitchService(ffmpeg_path=settings.FFMPEG_PATH)
ffmpeg_svc = FFmpegService(settings.FFMPEG_PATH, settings.FFPROBE_PATH)
wav2lip_svc= Wav2LipService()
upscale_svc= UpscaleService()

# In-memory job progress store
_job_progress: Dict[str, Dict[str, Any]] = {}


# ─── Single Edit ────────────────────────────────────────────────────────
@router.post("/edit", response_model=EditResponse)
async def edit_sentence(req: EditRequest):
    """
    Replace a sentence (start_word_id → end_word_id) with new_text.
    Synthesizes using Indic-F5, matches volume/speed, runs Wav2Lip, stitches video.
    """
    result = await _process_single_edit(req, job_id=None, progress_cb=None)
    return result


# ─── Batch Edit ─────────────────────────────────────────────────────────
@router.post("/batch-edit", response_model=BatchEditResponse)
async def batch_edit(req: BatchEditRequest):
    """
    Process multiple sentence replacements sequentially in order.
    """
    video_id   = req.video_id
    video_dir  = settings.TEMP_DIR / video_id
    transcript_path = video_dir / "transcript.json"

    if not transcript_path.exists():
        raise HTTPException(status_code=404, detail="Transcript not found.")

    total_shift = 0.0
    last_video_path = None

    for edit in sorted(req.edits, key=lambda e: e.start_word_id):
        single_req = EditRequest(
            video_id=video_id,
            start_word_id=edit.start_word_id,
            end_word_id=edit.end_word_id,
            new_text=edit.new_text,
            speaker=edit.speaker,
            language=edit.language,
            upscale=edit.upscale,
        )
        try:
            result = await _process_single_edit(single_req, job_id=None, progress_cb=None)
            total_shift += result.duration_shift_seconds
            last_video_path = result.video_path
        except Exception as e:
            logger.error(f"Batch edit failed at word {edit.start_word_id}: {e}")
            raise HTTPException(status_code=500, detail=f"Batch edit failed: {str(e)}")

    return BatchEditResponse(
        video_path=last_video_path or "",
        edit_count=len(req.edits),
        total_duration_shift_seconds=round(total_shift, 3),
    )


# ─── SSE Progress ───────────────────────────────────────────────────────
@router.post("/edit-async")
async def edit_sentence_async(req: EditRequest):
    """
    Start an async edit job. Returns a job_id.
    Poll /progress/{job_id} via SSE for updates.
    """
    job_id = uuid.uuid4().hex[:8]
    _job_progress[job_id] = {"step": "queued", "progress": 0, "done": False, "error": None, "result": None}

    async def _run():
        async def cb(step: str, pct: int, msg: str):
            _job_progress[job_id] = {
                "step": step, "progress": pct,
                "message": msg, "done": False, "error": None, "result": None,
            }
        try:
            result = await _process_single_edit(req, job_id=job_id, progress_cb=cb)
            _job_progress[job_id] = {
                "step": "done", "progress": 100, "done": True,
                "message": "Complete", "error": None,
                "result": result.model_dump(),
            }
        except Exception as e:
            _job_progress[job_id] = {
                "step": "error", "progress": 0, "done": True,
                "message": str(e), "error": str(e), "result": None,
            }

    asyncio.create_task(_run())
    return {"job_id": job_id}


@router.get("/progress/{job_id}")
async def stream_progress(job_id: str):
    """SSE endpoint — stream progress updates for a running edit job."""
    if job_id not in _job_progress:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def event_generator() -> AsyncGenerator[dict, None]:
        while True:
            state = _job_progress.get(job_id, {})
            yield {"data": json.dumps(state)}
            if state.get("done"):
                break
            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


# ─── Core Pipeline ───────────────────────────────────────────────────────
async def _process_single_edit(
    req: EditRequest,
    job_id: str = None,
    progress_cb=None,
) -> EditResponse:
    """
    Full pipeline for a single sentence replacement:
    1. Load transcript → find target sentence
    2. Harvest speaker reference (excluding target words)
    3. F5-TTS synthesis
    4. Volume match → ambient blend → speed stretch
    5. Replace audio segment
    6. Extract video segment → Wav2Lip sync → scale
    7. Stitch: pre | edited | post
    8. Mux final video + corrected audio
    9. Update transcript
    """
    async def _emit(step: str, pct: int, msg: str):
        logger.info(f"[{step}] {pct}% — {msg}")
        if progress_cb:
            await progress_cb(step, pct, msg)

    video_id  = req.video_id
    video_dir = settings.TEMP_DIR / video_id
    transcript_path = video_dir / "transcript.json"
    audio_path      = video_dir / "original_audio.wav"

    if not transcript_path.exists():
        raise HTTPException(status_code=404, detail="Transcript not found.")
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Original audio not found.")

    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript_data = json.load(f)

    words    = transcript_data["words"]
    language = req.language or transcript_data.get("language", "en")

    # ── 1. Find target word range ────────────────────────────────────
    await _emit("locate", 5, "Locating target sentence in timeline ...")

    target_words = [w for w in words if req.start_word_id <= w["id"] <= req.end_word_id]
    if not target_words:
        raise HTTPException(status_code=404, detail=f"Word IDs {req.start_word_id}–{req.end_word_id} not found.")

    start_time = target_words[0]["start"]
    end_time   = target_words[-1]["end"]
    orig_dur   = end_time - start_time
    speaker    = req.speaker or target_words[0].get("speaker", "SPEAKER_00")
    word_ids   = [w["id"] for w in target_words]

    # Backup original transcript once
    orig_transcript = video_dir / "transcript_original.json"
    if not orig_transcript.exists():
        shutil.copy(str(transcript_path), str(orig_transcript))

    # ── 2. Harvest speaker reference ────────────────────────────────
    await _emit("reference", 15, f"Extracting voice reference for {speaker} ...")

    ref_path = ref_svc.harvest_speaker_clips(
        words=words,
        exclude_word_ids=word_ids,
        speaker=speaker,
        audio_path=audio_path,
        video_dir=video_dir,
        max_duration=settings.MAX_REF_DURATION,
        output_name=f"ref_{req.start_word_id}_{req.end_word_id}.wav",
    )

    if not ref_path or not ref_path.exists():
        # Fallback 1: check if speaker has a pre-extracted best_ref.wav in registry
        best_ref_path = video_dir / "refs" / speaker / "best_ref.wav"
        if best_ref_path.exists():
            ref_path = best_ref_path
            logger.info(f"Using speaker registry best_ref fallback for {speaker}: {ref_path}")
        else:
            # Fallback 2: use full video audio track segment
            ref_path = video_dir / "fallback_ref.wav"
            ffmpeg_svc.extract_audio_segment(audio_path, ref_path, 0.0, min(15.0, orig_dur + 10))
            logger.info(f"Using general fallback_ref for {speaker}: {ref_path}")

    # ── 3. F5-TTS synthesis ─────────────────────────────────────────
    await _emit("synthesize", 30, "Synthesizing voice clone with Indic-F5 ...")

    cloned_path = video_dir / f"cloned_{req.start_word_id}_{req.end_word_id}.wav"
    f5tts_svc.synthesize(
        text=req.new_text,
        ref_audio_path=ref_path,
        output_wav_path=cloned_path,
        language=language,
        speed=settings.F5TTS_SPEED,
    )

    if not cloned_path.exists():
        raise RuntimeError("F5-TTS synthesis produced no output.")

    # ── 4a. Volume match ────────────────────────────────────────────
    await _emit("volume", 45, "Matching volume to original track ...")
    vol_path = video_dir / f"cloned_{req.start_word_id}_{req.end_word_id}_vol.wav"
    stitch_svc.match_volume(cloned_path, ref_path, vol_path)
    if vol_path.exists():
        try: cloned_path.unlink()
        except Exception: pass
        cloned_path = vol_path

    # ── 4b. Ambient noise blend ─────────────────────────────────────
    ambient_path = video_dir / "ambient.wav"
    if not ambient_path.exists():
        stitch_svc.extract_ambient_noise(audio_path, words, ambient_path)
    if ambient_path.exists():
        mixed_path = video_dir / f"cloned_{req.start_word_id}_{req.end_word_id}_mixed.wav"
        stitch_svc.mix_ambient_noise(cloned_path, ambient_path, mixed_path, ambient_volume=0.12)
        if mixed_path.exists():
            try: cloned_path.unlink()
            except Exception: pass
            cloned_path = mixed_path

    # ── 4c. Speed stretch ───────────────────────────────────────────
    new_dur = get_audio_duration(cloned_path)
    raw_ratio = new_dur / orig_dur if orig_dur > 0 else 1.0
    # Limit speed stretch ratio to prevent extreme chipmunk/slowdown or ffmpeg filter failures
    ratio = max(0.5, min(2.0, raw_ratio))

    if abs(ratio - 1.0) > 0.02:
        await _emit("stretch", 52, f"Adjusting audio speed (ratio={ratio:.3f}) ...")
        stretched = video_dir / f"cloned_{req.start_word_id}_{req.end_word_id}_stretch.wav"
        stitch_svc.stretch_audio(cloned_path, stretched, ratio)
        if stretched.exists():
            try: cloned_path.unlink()
            except Exception: pass
            cloned_path = stretched

    # Ensure the cloned audio matches the original duration EXACTLY (millisecond precision)
    aligned = video_dir / f"cloned_{req.start_word_id}_{req.end_word_id}_aligned.wav"
    pad_or_trim_audio(cloned_path, aligned, orig_dur, ffmpeg_path=settings.FFMPEG_PATH)
    if aligned.exists():
        try: cloned_path.unlink()
        except Exception: pass
        cloned_path = aligned
    new_dur = get_audio_duration(cloned_path)

    # ── 5. Replace audio segment ────────────────────────────────────
    await _emit("audio_stitch", 58, "Replacing audio segment in timeline ...")
    corrected_audio = video_dir / "corrected_audio.wav"
    stitch_svc.replace_segment_in_audio(audio_path, cloned_path, start_time, end_time, corrected_audio)

    shift = new_dur - orig_dur

    # ── 6. Video segment + Wav2Lip ──────────────────────────────────
    await _emit("video_extract", 65, "Extracting video segment ...")

    # Find original video
    orig_video = None
    for f in video_dir.iterdir():
        if f.name.startswith("original_video") and f.suffix in {".mp4", ".mov", ".avi", ".mkv"}:
            orig_video = f
            break
    if not orig_video:
        raise ValueError("Original video file not found in workspace.")

    pad    = 0.5
    seg_s  = max(0.0, start_time - pad)
    seg_e  = start_time + new_dur + pad
    seg_vid = video_dir / "seg_orig.mp4"
    seg_aud = video_dir / "seg_audio.wav"
    seg_syn = video_dir / "seg_synced.mp4"
    seg_scl = video_dir / "seg_scaled.mp4"

    ffmpeg_svc.extract_video_segment(orig_video, seg_vid, seg_s, seg_e, accurate=True)
    ffmpeg_svc.extract_audio_segment(corrected_audio, seg_aud, seg_s, seg_e - seg_s)

    await _emit("wav2lip", 72, "Running Wav2Lip face sync ...")
    wav2lip_svc.sync_lips(seg_vid, seg_aud, seg_syn)

    # Scale to original dimensions
    orig_w, orig_h = ffmpeg_svc.get_video_dimensions(orig_video)
    ffmpeg_svc.scale_video(seg_syn, seg_scl, orig_w, orig_h)

    # ── 7. Stitch via video timeline concatenation ──
    await _emit("stitch", 82, "Splicing synced segment into video timeline ...")
    
    orig_total_dur = ffmpeg_svc.get_duration(orig_video)
    
    pre_video = video_dir / "pre_video.mp4"
    post_video = video_dir / "post_video.mp4"
    vid_word = video_dir / "vid_word.mp4"
    tmp_overlay = video_dir / "tmp_overlay.mp4"

    # Trim padded segment to exact word window (duration: new_dur)
    ffmpeg_svc.extract_video_segment(seg_scl, vid_word, pad, pad + new_dur, accurate=True)

    # Optional Real-ESRGAN upscaling layer
    if req.upscale:
        await _emit("upscale", 85, "Upscaling mouth segment with Real-ESRGAN ...")
        try:
            upscaled_vid_word = video_dir / "vid_word_upscaled.mp4"
            upscale_svc.upscale_video(vid_word, upscaled_vid_word)
            if upscaled_vid_word.exists():
                # Scale the upscaled segment back to original dimensions to prevent FFmpeg concat resolution mismatch
                scaled_back_vid_word = video_dir / "vid_word_scaled_back.mp4"
                ffmpeg_svc.scale_video(upscaled_vid_word, scaled_back_vid_word, orig_w, orig_h)
                if scaled_back_vid_word.exists():
                    try: vid_word.unlink()
                    except Exception: pass
                    try: upscaled_vid_word.unlink()
                    except Exception: pass
                    vid_word = scaled_back_vid_word
        except Exception as upscale_err:
            logger.warning(f"Upscaling failed, using non-upscaled segment: {upscale_err}")

    parts = []
    
    # Pre-segment: from 0.0 to start_time
    if start_time > 0.05:
        ffmpeg_svc.extract_video_segment(orig_video, pre_video, 0.0, start_time, accurate=True)
        if pre_video.exists():
            parts.append(pre_video)
            
    # Mid-segment: vid_word
    parts.append(vid_word)
    
    # Post-segment: from start_time + orig_dur to end of video
    post_start = start_time + orig_dur
    if (orig_total_dur - post_start) > 0.05:
        ffmpeg_svc.extract_video_segment(orig_video, post_video, post_start, orig_total_dur, accurate=True)
        if post_video.exists():
            parts.append(post_video)
            
    # Concatenate video parts to construct correct duration video
    ffmpeg_svc.concat_videos(parts, tmp_overlay)

    # ── 8. Mux final video ──────────────────────────────────────────
    await _emit("render", 92, "Rendering final video ...")
    final_name = f"{video_id}_edit_{req.start_word_id}_{req.end_word_id}.mp4"
    final_path = settings.OUTPUT_DIR / final_name
    ffmpeg_svc.mux_video_audio(tmp_overlay, corrected_audio, final_path)

    # Cleanup temp segment files
    for p in [seg_vid, seg_aud, seg_syn, seg_scl, vid_word, pre_video, post_video, tmp_overlay]:
        if p.exists():
            try: p.unlink()
            except Exception: pass

    # ── 9. Update transcript ────────────────────────────────────────
    for w in words:
        if req.start_word_id <= w["id"] <= req.end_word_id:
            w["text"] = f"[EDITED] {req.new_text}"
    for w in words:
        if w["start"] > end_time - 0.01:
            w["start"] = round(w["start"] + shift, 3)
            w["end"]   = round(w["end"]   + shift, 3)

    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(transcript_data, f, indent=2, ensure_ascii=False)

    await _emit("done", 100, "Edit complete!")
    logger.info(f"Edit complete: {final_path.name}, shift={shift:+.3f}s")

    return EditResponse(
        video_path=f"outputs/{final_name}",
        start_word_id=req.start_word_id,
        end_word_id=req.end_word_id,
        new_text=req.new_text,
        duration_shift_seconds=round(shift, 3),
    )
