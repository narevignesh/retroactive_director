"""
Singleton model manager — loads each AI model exactly once.
Thread-safe lazy initialization. All services should call these
getters instead of constructing models directly.
"""
import threading
import logging
from typing import Optional

logger = logging.getLogger("retroactive-director.model-manager")

_lock = threading.Lock()

# ─── Cached instances ────────────────────────────────────────────────
_f5tts_instance = None
_whisper_instance = None
_pyannote_instance = None
_wav2lip_instance = None
_indicf5_instance = None
_cosyvoice_instance = None


def get_f5tts():
    """Return cached F5TTS instance, loading on first call."""
    global _f5tts_instance
    if _f5tts_instance is None:
        with _lock:
            if _f5tts_instance is None:
                from app.config import settings
                try:
                    from f5_tts.api import F5TTS
                    device = settings.DEVICE
                    ckpt   = settings.F5TTS_CKPT_FILE or None
                    vocab  = settings.F5TTS_VOCAB_FILE or None

                    kwargs = dict(model_type=settings.F5TTS_MODEL_TYPE, device=device)
                    if ckpt:
                        kwargs["ckpt_file"] = ckpt
                    if vocab:
                        kwargs["vocab_file"] = vocab

                    logger.info(f"Loading F5-TTS model (device={device}) ...")
                    _f5tts_instance = F5TTS(**kwargs)
                    logger.info("F5-TTS loaded successfully.")
                except Exception as e:
                    logger.error(f"Failed to load F5-TTS: {e}")
                    raise
    return _f5tts_instance


def get_whisper():
    """Return cached Faster-Whisper model, loading on first call."""
    global _whisper_instance
    if _whisper_instance is None:
        with _lock:
            if _whisper_instance is None:
                from app.config import settings
                try:
                    from faster_whisper import WhisperModel
                    logger.info(f"Loading Whisper ({settings.WHISPER_MODEL_SIZE}) ...")
                    _whisper_instance = WhisperModel(
                        settings.WHISPER_MODEL_SIZE,
                        device=settings.DEVICE,
                        compute_type=settings.WHISPER_COMPUTE_TYPE,
                    )
                    logger.info("Whisper loaded successfully.")
                except Exception as e:
                    logger.error(f"Failed to load Whisper: {e}")
                    raise
    return _whisper_instance


def get_pyannote():
    """Return cached Pyannote pipeline, loading on first call."""
    global _pyannote_instance
    if _pyannote_instance is None:
        with _lock:
            if _pyannote_instance is None:
                from app.config import settings
                try:
                    from pyannote.audio import Pipeline
                    import torch
                    logger.info("Loading Pyannote speaker diarization pipeline ...")
                    pipeline = Pipeline.from_pretrained(
                        settings.DIARIZATION_MODEL,
                        use_auth_token=settings.HF_TOKEN,
                    )
                    if settings.DEVICE == "cuda":
                        import torch
                        pipeline = pipeline.to(torch.device("cuda"))
                    _pyannote_instance = pipeline
                    logger.info("Pyannote loaded successfully.")
                except Exception as e:
                    logger.error(f"Failed to load Pyannote: {e}")
                    raise
    return _pyannote_instance


def get_indicf5():
    """Return custom loaded Indic-F5 DiT model + vocoder, cached on first call."""
    global _indicf5_instance
    if _indicf5_instance is None:
        with _lock:
            if _indicf5_instance is None:
                from app.config import settings
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file
                
                # Append Indic-F5 directory to sys.path to resolve internal imports
                import sys
                indic_path = str(settings.BASE_DIR / "app" / "services" / "Indic-F5" / "IndicF5")
                if indic_path not in sys.path:
                    sys.path.insert(0, indic_path)
                
                # We need standard torch load patch in config.py active
                from f5_tts.infer.utils_infer import load_model, load_vocoder
                from f5_tts.model import DiT
                import torch

                try:
                    logger.info("Loading Indic-F5 model on CPU ...")
                    device = "cpu"
                    
                    # 1. Vocoder
                    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)
                    
                    # 2. Download weights and vocab from public mirror
                    repo_id = settings.INDICF5_REPO_ID
                    safetensors_path = hf_hub_download(repo_id, filename="model.safetensors")
                    vocab_path = hf_hub_download(repo_id, filename="checkpoints/vocab.txt")
                    
                    # 3. Instantiate model architecture
                    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
                    ema_model = load_model(
                        model_cls=DiT,
                        model_cfg=model_cfg,
                        mel_spec_type="vocos",
                        vocab_file=vocab_path,
                        device=device
                    )
                    
                    # 4. Load state dict and clean keys
                    state_dict = load_file(safetensors_path, device=device)
                    cleaned_state_dict = {}
                    for k, v in state_dict.items():
                        new_k = k
                        if new_k.startswith("ema_model._orig_mod."):
                            new_k = new_k.replace("ema_model._orig_mod.", "")
                        elif new_k.startswith("ema_model."):
                            new_k = new_k.replace("ema_model.", "")
                        cleaned_state_dict[new_k] = v
                        
                    ema_model.load_state_dict(cleaned_state_dict, strict=False)
                    ema_model.eval()
                    
                    _indicf5_instance = {
                        "model": ema_model,
                        "vocoder": vocoder,
                        "vocab_file": vocab_path,
                    }
                    logger.info("Indic-F5 loaded successfully.")
                except Exception as e:
                    logger.error(f"Failed to load Indic-F5: {e}")
                    raise
    return _indicf5_instance


def get_cosyvoice():
    """Return cached CosyVoice model instance, loading on first call."""
    global _cosyvoice_instance
    if _cosyvoice_instance is None:
        with _lock:
            if _cosyvoice_instance is None:
                from app.config import settings
                import sys
                
                # Append paths to sys.path for local loading of CosyVoice & Matcha-TTS
                cosy_path = str(settings.COSYVOICE_CODEPATH)
                matcha_path = str(settings.COSYVOICE_CODEPATH / "third_party" / "Matcha-TTS")
                if cosy_path not in sys.path:
                    sys.path.insert(0, cosy_path)
                if matcha_path not in sys.path:
                    sys.path.insert(0, matcha_path)
                    
                try:
                    logger.info("Downloading CosyVoice weights via modelscope ...")
                    from modelscope import snapshot_download
                    model_dir = settings.COSYVOICE_MODEL_DIR
                    model_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Download using modelscope snapshot (with offline fallback)
                    try:
                        snapshot_download(
                            model_id=settings.COSYVOICE_MODEL_ID,
                            local_dir=str(model_dir)
                        )
                    except Exception as download_error:
                        if (model_dir / "cosyvoice.yaml").exists():
                            logger.warning(f"Offline or network failed; using cached CosyVoice weights at {model_dir}: {download_error}")
                        else:
                            logger.error(f"Failed to fetch CosyVoice weights and no cache exists: {download_error}")
                            raise download_error
                    
                    logger.info("Initializing CosyVoice AutoModel on CPU ...")
                    from cosyvoice.cli.cosyvoice import AutoModel
                    _cosyvoice_instance = AutoModel(model_dir=str(model_dir))
                    
                    # Convert Qwen2 model to float32 to avoid precision issues and loop generation collapse on CPU
                    if hasattr(_cosyvoice_instance, 'model') and hasattr(_cosyvoice_instance.model, 'llm'):
                        logger.info("Converting CosyVoice LLM component to float32...")
                        _cosyvoice_instance.model.llm.llm.model.float()
                        
                    logger.info("CosyVoice loaded successfully.")
                except Exception as e:
                    logger.error(f"Failed to load CosyVoice: {e}")
                    raise
    return _cosyvoice_instance


def get_wav2lip():
    """Return cached Wav2Lip model, loading on first call."""
    global _wav2lip_instance
    if _wav2lip_instance is None:
        with _lock:
            if _wav2lip_instance is None:
                from app.config import settings
                try:
                    import sys, os
                    sys.path.insert(0, str(settings.WAV2LIP_CODEPATH))
                    import torch
                    from models import Wav2Lip as Wav2LipModel  # type: ignore

                    ckpt = settings.WAV2LIP_CHECKPOINT_PATH
                    if not ckpt.exists():
                        raise FileNotFoundError(f"Wav2Lip checkpoint not found: {ckpt}")

                    logger.info("Loading Wav2Lip model (CPU) ...")
                    checkpoint = torch.load(str(ckpt), map_location="cpu")
                    state = checkpoint.get("state_dict", checkpoint)
                    model = Wav2LipModel()
                    model.load_state_dict(state)
                    model.eval()
                    _wav2lip_instance = model
                    logger.info("Wav2Lip loaded successfully.")
                except Exception as e:
                    logger.warning(f"Failed to load Wav2Lip (lip sync disabled): {e}")
                    _wav2lip_instance = None   # graceful degradation
    return _wav2lip_instance


def clear_all():
    """Release all cached models (for testing / memory management)."""
    global _f5tts_instance, _whisper_instance, _pyannote_instance, _wav2lip_instance, _indicf5_instance, _cosyvoice_instance
    with _lock:
        _f5tts_instance = None
        _whisper_instance = None
        _pyannote_instance = None
        _wav2lip_instance = None
        _indicf5_instance = None
        _cosyvoice_instance = None
    logger.info("All cached models cleared.")
