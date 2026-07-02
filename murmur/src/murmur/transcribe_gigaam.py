"""
GigaAM-based transcriber compatible with MurMur's Transcriber interface.

Single source of truth for GigaAM model loading (HuggingFace fallback),
preloading, and the transcriber factory.
"""
import importlib
import os
import tempfile
import wave
from pathlib import Path

import numpy as np

from .config import Config

# ── HuggingFace model location (single source of truth) ─────────────────────
HF_REPO_ID = "ai-sage/GigaAM-v3"
HF_WEIGHTS_FILE = "pytorch_model.bin"


def _auto_detect_device() -> str:
    """Return 'cuda' if available, else 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class GigaAMTranscriber:
    """
    Drop-in replacement for MurMur's faster-whisper Transcriber.
    Accepts numpy audio arrays and returns transcribed text.
    """

    def __init__(self, config=None, model_name: str = "v3_e2e_rnnt", device: str = "auto"):
        """
        Initialize GigaAM transcriber.

        Args:
            config: MurMur Config object (optional). If provided, reads
                    config.gigaam_model, config.gigaam_device, config.offline_mode.
            model_name: GigaAM model variant (e.g. v3_e2e_rnnt, v3_e2e_ctc).
                        Ignored if config is provided.
            device: 'auto', 'cpu', or 'cuda'. Ignored if config is provided.
        """
        if config is not None:
            self._model_name = getattr(config, "gigaam_model", "v3_e2e_rnnt")
            requested_device = getattr(config, "gigaam_device", "auto")
            self._offline_mode = getattr(config, "offline_mode", False)
        else:
            self._model_name = model_name
            requested_device = device
            self._offline_mode = False

        self.device = _auto_detect_device() if requested_device == "auto" else requested_device
        self._auto_detected = requested_device == "auto"
        self._language = getattr(config, "language", "ru") if config else "ru"
        self.compute_type = "N/A"  # compatibility with whisper transcriber

        print(f"  Loading GigaAM model: {self._model_name} on {self.device}...")
        self._model = self._load_model()
        print(f"  GigaAM model loaded.")

    def _load_model(self):
        """Load GigaAM model, falling back to HuggingFace if CDN is blocked."""
        try:
            import gigaam
            return gigaam.load_model(self._model_name)
        except Exception as e:
            print(f"  Could not load from GigaAM CDN: {e}")
            print("  Falling back to HuggingFace...")
            return self._load_from_huggingface()

    def _load_from_huggingface(self):
        """Load GigaAM v3 RNNT from HuggingFace (manual init avoids meta-device bugs)."""
        from transformers import AutoConfig
        from huggingface_hub import hf_hub_download
        import torch

        local_only = self._offline_mode
        if local_only:
            print("  Offline mode: using local cache only (no HF connection).")

        config = AutoConfig.from_pretrained(
            HF_REPO_ID, trust_remote_code=True, local_files_only=local_only
        )

        # Import the cached modeling module and model class directly.
        module = importlib.import_module(config.__module__)
        model_class = getattr(module, config.auto_map["AutoModel"].split(".")[-1])

        print("  Instantiating GigaAM model from config...")
        model = model_class(config)

        print("  Downloading/loading model weights...")
        weights_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_WEIGHTS_FILE,
            local_files_only=local_only,
        )
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)

        device = torch.device(self.device)
        model = model.to(device)
        model.eval()
        return model

    def switch_to_cpu(self):
        """Reload the model on CPU (called after a CUDA failure)."""
        print("  WARNING: CUDA unavailable — reloading GigaAM model on CPU.")
        self.device = "cpu"
        self._model = self._load_model()

    def _save_array_to_wav(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
    ) -> str:
        """Save numpy audio array to a temporary WAV file."""
        temp_dir = Path(tempfile.gettempdir()) / "murmur_gigaam"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"murmur_gigaam_{os.getpid()}_{id(audio_data)}.wav"

        # Normalize float32 [-1.0, 1.0] to int16
        if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
            audio_int16 = np.clip(audio_data * 32767, -32768, 32767).astype(np.int16)
        elif audio_data.dtype == np.int16:
            audio_int16 = audio_data
        else:
            audio_int16 = audio_data.astype(np.int16)

        with wave.open(str(temp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())

        return str(temp_path)

    def transcribe(self, audio: np.ndarray) -> str:
        """
        Transcribe a numpy audio array.

        Args:
            audio: Mono float32 numpy array at 16 kHz.

        Returns:
            Recognized text string.
        """
        if audio.size == 0:
            return ""

        temp_path = None
        try:
            temp_path = self._save_array_to_wav(audio, sample_rate=16000)
            result = self._model.transcribe(temp_path)

            # GigaAM may return string or object with .text/.words
            if isinstance(result, str):
                return result.strip()
            if hasattr(result, "text"):
                return str(result.text).strip()
            if hasattr(result, "words"):
                return " ".join(str(w.text) for w in result.words).strip()
            return str(result).strip()

        except Exception as exc:
            print(f"  GigaAM transcription error: {exc}")
            return ""

        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


def preload_model(model_name: str = "v3_e2e_rnnt", offline: bool = False):
    """
    Pre-download and cache the GigaAM model so first run is fast.

    Used by scripts/download-models.ps1 instead of duplicating load logic.
    """
    print(f"Preloading GigaAM model: {model_name} ...")
    transcriber = GigaAMTranscriber(model_name=model_name, device="cpu")
    # Force HuggingFace path to ensure cache is populated
    transcriber._offline_mode = offline
    transcriber._load_from_huggingface()
    print("Preload complete.")


def create_transcriber(config):
    """
    Factory that returns a GigaAM transcriber based on config.
    (Whisper backend removed — GigaAM is the only backend.)
    """
    return GigaAMTranscriber(config)
