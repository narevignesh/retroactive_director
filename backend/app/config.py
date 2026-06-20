import os
import sys
import torch
import types
from pathlib import Path
from pydantic_settings import BaseSettings

# ─── Mock problematic packages that cause lazy import failures ─────────
class _MockLoader:
    def create_module(self, spec):
        fullname = spec.name
        if fullname not in sys.modules:
            mock = types.ModuleType(fullname)
            mock.__path__ = []
            class _DummyMeta(type):
                def __getattr__(cls, name):
                    if name.startswith("__") and name.endswith("__"):
                        raise AttributeError(name)
                    return cls
            class _Dummy(metaclass=_DummyMeta):
                def __init__(self, *a, **kw): pass
                def __getattr__(self, name): return _Dummy
            def _getattr(name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return _Dummy
            mock.__getattr__ = _getattr
            sys.modules[fullname] = mock
        return sys.modules[fullname]
    def exec_module(self, module): pass

class _MockFinder:
    _MOCKED = {"flair", "k2", "spacy"}
    def find_spec(self, fullname, path, target=None):
        if fullname in self._MOCKED or any(fullname.startswith(p + ".") for p in self._MOCKED):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, _MockLoader())
        return None

if not any(isinstance(f, _MockFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _MockFinder())

# ─── Patch torch.load for PyTorch 2.6+ weights_only issues ───────────
try:
    _orig_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        if kwargs.get("weights_only", True) is False:
            return _orig_torch_load(*args, **kwargs)
        try:
            return _orig_torch_load(*args, **kwargs)
        except Exception as e:
            if len(args) > 0 and hasattr(args[0], "seek"):
                try: args[0].seek(0)
                except Exception: pass
            kwargs["weights_only"] = False
            try: return _orig_torch_load(*args, **kwargs)
            except Exception: raise e
    torch.load = _patched_torch_load
except Exception:
    pass

# ─── Patch huggingface_hub for use_auth_token parameter compatibility ─
try:
    import huggingface_hub
    import huggingface_hub.file_download
    
    _orig_hf_download = huggingface_hub.hf_hub_download
    def _patched_hf_download(*args, **kwargs):
        if "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")
        return _orig_hf_download(*args, **kwargs)
        
    huggingface_hub.hf_hub_download = _patched_hf_download
    huggingface_hub.file_download.hf_hub_download = _patched_hf_download
except Exception:
    pass

# ─── Patch torchaudio for older API compatibility ─────────────────────
try:
    import torchaudio
    import soundfile as sf
    if not hasattr(torchaudio, "AudioMetaData"):
        class _AudioMeta:
            def __init__(self, num_frames=0, sample_rate=16000):
                self.num_frames = num_frames; self.sample_rate = sample_rate
        torchaudio.AudioMetaData = _AudioMeta
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
    if not hasattr(torchaudio, "info"):
        def _mock_info(filepath, backend=None):
            try:
                info = sf.info(str(filepath))
                return torchaudio.AudioMetaData(info.frames, info.samplerate)
            except Exception:
                return torchaudio.AudioMetaData(0, 16000)
        torchaudio.info = _mock_info

    # Patch torchaudio.load to use soundfile safely (handling spaces in windows paths)
    _orig_torchaudio_load = torchaudio.load
    def _patched_torchaudio_load(filepath, *args, **kwargs):
        try:
            return _orig_torchaudio_load(filepath, *args, **kwargs)
        except Exception:
            import soundfile as sf_local
            import torch as torch_local
            data, samplerate = sf_local.read(str(filepath), dtype='float32')
            if len(data.shape) == 1:
                tensor = torch_local.from_numpy(data).unsqueeze(0)
            else:
                tensor = torch_local.from_numpy(data).t()
            return tensor, samplerate
    torchaudio.load = _patched_torchaudio_load
except Exception:
    pass

# ─── Patch torchvision for realesrgan / basicsr compat ───────────────
try:
    import torchvision.transforms.functional as _F
    _ftn = types.ModuleType("torchvision.transforms.functional_tensor")
    _ftn.rgb_to_grayscale = _F.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = _ftn
except Exception:
    pass

# ─── Path definitions ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEMP_DIR    = BASE_DIR / "temp"
DEFAULT_OUTPUT_DIR  = BASE_DIR / "outputs"
DEFAULT_MODELS_DIR  = BASE_DIR / "models"
DEFAULT_PROCESSED_DIR = BASE_DIR / "processed"

# ─── Auto-detect device ───────────────────────────────────────────────
_CUDA = torch.cuda.is_available()
_AUTO_DEVICE = "cuda" if _CUDA else "cpu"
_AUTO_COMPUTE = "float16" if _CUDA else "int8"


class Settings(BaseSettings):
    BASE_DIR: Path = BASE_DIR
    # App
    APP_NAME: str = "Retroactive Director API"
    DEBUG: bool = True

    # Storage
    TEMP_DIR:      Path = DEFAULT_TEMP_DIR
    OUTPUT_DIR:    Path = DEFAULT_OUTPUT_DIR
    MODELS_DIR:    Path = DEFAULT_MODELS_DIR
    PROCESSED_DIR: Path = DEFAULT_PROCESSED_DIR

    # HuggingFace
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    # Device
    DEVICE: str = _AUTO_DEVICE   # "cuda" or "cpu"

    # Whisper
    WHISPER_MODEL_SIZE:   str = "small"
    WHISPER_COMPUTE_TYPE: str = _AUTO_COMPUTE

    # Pyannote
    DIARIZATION_MODEL: str = "pyannote/speaker-diarization-3.1"

    # F5-TTS (Indic-F5)
    F5TTS_MODEL_TYPE: str  = "F5-TTS"
    F5TTS_CKPT_FILE:  str  = ""   # empty = auto-download from HuggingFace
    F5TTS_VOCAB_FILE: str  = ""   # empty = use bundled default
    F5TTS_SPEED:      float = 1.0

    # Indic-F5
    INDICF5_REPO_ID: str = "6Morpheus6/IndicF5"

    # CosyVoice
    COSYVOICE_CODEPATH:  Path = BASE_DIR / "app" / "services" / "CosyVoice"
    COSYVOICE_MODEL_DIR: Path = DEFAULT_MODELS_DIR / "CosyVoice"
    COSYVOICE_MODEL_ID:  str  = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"  # Latest state-of-the-art CosyVoice 3.0 model

    # Reference audio
    MAX_REF_DURATION: float = 20.0   # seconds

    # Duration matching
    DURATION_TOLERANCE: float = 0.1  # ±100ms
    MIN_STRETCH_RATIO:  float = 0.75
    MAX_STRETCH_RATIO:  float = 1.30

    # Wav2Lip
    WAV2LIP_CHECKPOINT_PATH: Path = DEFAULT_MODELS_DIR / "wav2lip_gan.pth"
    WAV2LIP_CODEPATH:         Path = BASE_DIR / "app" / "services" / "wav2lip"
    USE_MODAL: bool = False

    # FFmpeg
    FFMPEG_PATH:  str = "ffmpeg"
    FFPROBE_PATH: str = "ffprobe"

    class Config:
        env_file = (
            str(BASE_DIR.parent / ".env"),
            str(BASE_DIR.parent.parent / ".env"),
        )
        extra = "allow"


settings = Settings()

# Ensure directories exist
for _d in [settings.TEMP_DIR, settings.OUTPUT_DIR, settings.MODELS_DIR, settings.PROCESSED_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
