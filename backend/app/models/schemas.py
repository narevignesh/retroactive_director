"""
Pydantic schemas for all API request/response models.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ─── Transcript ───────────────────────────────────────────────────────
class TranscriptWord(BaseModel):
    id: int
    text: str
    start: float
    end: float
    speaker: str
    confidence: Optional[float] = None


class SentenceGroup(BaseModel):
    id: int
    text: str
    start: float
    end: float
    speaker: str
    word_ids: List[int]
    start_word_id: int
    end_word_id: int
    original_text: Optional[str] = None
    edited_text: Optional[str] = None
    changed: bool = False


# ─── Speaker Registry ────────────────────────────────────────────────
class ReferenceClip(BaseModel):
    path: str
    duration: float
    score: float
    text: str


class SpeakerInfo(BaseModel):
    speaker_id: str
    references: List[ReferenceClip] = []
    total_speech_duration: float = 0.0
    sentence_count: int = 0
    word_count: int = 0


class SpeakerRegistry(BaseModel):
    video_id: str
    speakers: Dict[str, SpeakerInfo] = {}


# ─── Edit Requests ───────────────────────────────────────────────────
class EditRequest(BaseModel):
    video_id: str = Field(..., description="Unique ID of the uploaded video")
    start_word_id: int = Field(..., description="ID of the first word of the target sentence")
    end_word_id: int   = Field(..., description="ID of the last word of the target sentence")
    new_text: str      = Field(..., description="Replacement dialogue text")
    speaker: Optional[str] = Field(None, description="Force a specific speaker ID (optional)")
    language: Optional[str] = Field(None, description="Target language override (optional)")
    upscale: Optional[bool] = Field(False, description="Upscale the generated video segment using Real-ESRGAN (optional)")


class BatchEditItem(BaseModel):
    start_word_id: int
    end_word_id: int
    new_text: str
    speaker: Optional[str] = None
    language: Optional[str] = None
    upscale: Optional[bool] = False


class BatchEditRequest(BaseModel):
    video_id: str
    edits: List[BatchEditItem] = Field(..., min_length=1)


class EditResponse(BaseModel):
    video_path: str
    start_word_id: int
    end_word_id: int
    new_text: str
    duration_shift_seconds: float


class BatchEditResponse(BaseModel):
    video_path: str
    edit_count: int
    total_duration_shift_seconds: float


# ─── Progress Updates (SSE) ──────────────────────────────────────────
class ProgressUpdate(BaseModel):
    job_id: str
    step: str
    progress: int          # 0-100
    message: str
    done: bool = False
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


# ─── Upload ──────────────────────────────────────────────────────────
class UploadResponse(BaseModel):
    video_id: str
    filename: str
    video_path: str
    audio_path: str
    duration_seconds: float


# ─── Transcript API ──────────────────────────────────────────────────
class TranscriptResponse(BaseModel):
    video_id: str
    language: str
    words: List[TranscriptWord]
    sentences: List[SentenceGroup]
    speaker_count: int


# ─── Render ──────────────────────────────────────────────────────────
class RenderRequest(BaseModel):
    video_id: str
    audio_path: Optional[str] = None   # override corrected audio path


class RenderResponse(BaseModel):
    video_path: str
    duration_seconds: float
