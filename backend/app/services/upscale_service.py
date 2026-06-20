import os
import urllib.request
import logging
from pathlib import Path
import cv2
import numpy as np
import torch
from app.config import settings

logger = logging.getLogger("retroactive-director.services.upscale")

class UpscaleService:
    def __init__(self):
        self.model_name = "realesr-general-x4v3"
        self.scale = 4
        self.model_path = settings.MODELS_DIR / f"{self.model_name}.pth"
        self.download_url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/{self.model_name}.pth"
        self._upsampler = None

    def _download_weights(self):
        if not self.model_path.exists():
            logger.info(f"Downloading Real-ESRGAN weights from {self.download_url} to {self.model_path}...")
            settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            # Download weights with requests or urllib
            try:
                urllib.request.urlretrieve(self.download_url, str(self.model_path))
                logger.info("Real-ESRGAN weights downloaded successfully.")
            except Exception as e:
                logger.error(f"Failed to download weights from Github: {e}")
                # Secondary backup download fallback (if github is blocked or rate-limited)
                # For this task, the primary URL is standard
                raise e

    def _get_upsampler(self):
        if self._upsampler is None:
            self._download_weights()
            from realesrgan import RealESRGANer
            from basicsr.archs.srvggnetcompact_arch import SRVGGNetCompact

            # Initialize srvggnetcompact model architecture for realesr-general-x4v3
            model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=8, scale=self.scale)
            
            # Determine running device
            device = "cuda" if torch.cuda.is_available() and settings.DEVICE == "cuda" else "cpu"
            half = True if device == "cuda" else False
            
            logger.info(f"Initializing Real-ESRGAN upsampler on device: {device} (half={half})")
            
            self._upsampler = RealESRGANer(
                scale=self.scale,
                model_path=str(self.model_path),
                model=model,
                tile=400, # Chunks frame up to save memory/VRAM
                tile_pad=10,
                pre_pad=0,
                half=half,
                device=device
            )
        return self._upsampler

    def upscale_video(self, input_video: Path, output_video: Path) -> Path:
        """
        Upscales the video frame-by-frame using Real-ESRGAN.
        If Real-ESRGAN is not installed or fails, falls back to standard high-quality OpenCV interpolation resizing.
        """
        logger.info(f"Starting Real-ESRGAN upscale for: {input_video}")
        output_video.parent.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file for upscaling: {input_video}")
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        target_width = width * self.scale
        target_height = height * self.scale
        
        logger.info(f"Upscaling from {width}x{height} to {target_width}x{target_height} ({total_frames} frames @ {fps} FPS)")
        
        temp_out = output_video.parent / f"upscaled_tmp_{output_video.name}"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(temp_out), fourcc, fps, (target_width, target_height))
        
        use_fallback = False
        upsampler = None
        try:
            upsampler = self._get_upsampler()
        except Exception as e:
            logger.warning(f"Real-ESRGAN upsampler initialization failed: {e}. Falling back to OpenCV bicubic resizing.")
            use_fallback = True
            
        try:
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                enhanced_frame = None
                if not use_fallback and upsampler is not None:
                    try:
                        enhanced_frame, _ = upsampler.enhance(frame, outscale=self.scale)
                    except Exception as enhance_err:
                        logger.warning(f"Real-ESRGAN frame enhancement failed at frame {frame_idx}: {enhance_err}. Falling back to OpenCV.")
                
                if enhanced_frame is None:
                    # High-quality fallback resizing using OpenCV
                    enhanced_frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                
                out.write(enhanced_frame)
                
                frame_idx += 1
                if frame_idx % 10 == 0 or frame_idx == total_frames:
                    logger.info(f"Upscaled frame {frame_idx}/{total_frames} ({(frame_idx/total_frames)*100:.1f}%)")
                    
        finally:
            cap.release()
            out.release()
            
        # Rename temp_out to output_video
        if temp_out.exists():
            if output_video.exists():
                try: output_video.unlink()
                except Exception: pass
            os.rename(str(temp_out), str(output_video))
            logger.info(f"Upscale complete. Saved to: {output_video}")
            return output_video
        else:
            raise RuntimeError("Upscaling did not produce any output file.")

