import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Backend selection
    backend: str = "whisper"  # "whisper" | "gigaam"

    # GigaAM settings
    gigaam_model: str = "v3_e2e_rnnt"
    gigaam_device: str = "auto"  # "auto" | "cpu" | "cuda"

    # Whisper settings
    model: str = "base"
    language: str = "de"
    hotkey: str = "F9"
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    compute_type: str = (
        "auto"  # "auto" | "int8" | "int8_float32" | "float16" | "float32"
    )

    inject_delay_ms: int = 0
    max_recording_seconds: int = 25  # 0 = unlimited
    auto_inject: bool = False
    offline_mode: bool = False
    tray: bool = True
    overlay: bool = True
    overlay_always_on_top: bool = True
    overlay_raise_on_hotkey: bool = True
    overlay_x: int = -1
    overlay_y: int = -1
    wake_word: str = ""
    wake_word_threshold: float = 0.5


def load_config() -> Config:
    config_path = Path.home() / ".config" / "murmur" / "config.toml"
    defaults = Config()

    if not config_path.exists():
        return defaults

    with open(config_path, "rb") as f:
        data = tomllib.load(f)

    return Config(
        backend=data.get("backend", defaults.backend),
        gigaam_model=data.get("gigaam_model", defaults.gigaam_model),
        gigaam_device=data.get("gigaam_device", defaults.gigaam_device),
        model=data.get("model", defaults.model),
        language=data.get("language", defaults.language),
        hotkey=data.get("hotkey", defaults.hotkey),
        device=data.get("device", defaults.device),
        compute_type=data.get("compute_type", defaults.compute_type),
        inject_delay_ms=data.get("inject_delay_ms", defaults.inject_delay_ms),
        auto_inject=data.get("auto_inject", defaults.auto_inject),
        offline_mode=data.get("offline_mode", defaults.offline_mode),
        tray=data.get("tray", defaults.tray),
        overlay=data.get("overlay", defaults.overlay),
        overlay_always_on_top=data.get(
            "overlay_always_on_top", defaults.overlay_always_on_top
        ),
        overlay_raise_on_hotkey=data.get(
            "overlay_raise_on_hotkey", defaults.overlay_raise_on_hotkey
        ),
        overlay_x=data.get("overlay_x", defaults.overlay_x),
        overlay_y=data.get("overlay_y", defaults.overlay_y),
        wake_word=data.get("wake_word", defaults.wake_word),
        wake_word_threshold=data.get(
            "wake_word_threshold", defaults.wake_word_threshold
        ),
    )
