"""Configuration, model path discovery, and persistent user settings for Shiokaze."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

ProviderName = Literal["claude", "gemini"]

APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Shiokaze"
SETTINGS_PATH = APP_SUPPORT_DIR / "settings.json"
DEFAULT_MODELS_DIR = APP_SUPPORT_DIR / "models"

_ASSETS_FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"


@dataclass
class Settings:
    """User-configurable settings persisted to Application Support."""

    provider: ProviderName = "claude"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    claude_model: str = "claude-sonnet-4-6"
    gemini_model: str = "gemini-2.5-flash"
    live_interval_ms: int = 750
    bubble_confidence: float = 0.35
    hide_from_capture: bool = True
    region: list[int] | None = None  # [left, top, width, height] in logical points, or None for full screen
    font_family: str = "Arial"
    min_font_size: int = 6
    max_font_size: int = 28

    @classmethod
    def load(cls) -> Settings:
        """Load settings from disk, falling back to defaults and environment keys."""
        data: dict = {}
        if SETTINGS_PATH.is_file():
            try:
                data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            except Exception:
                data = {}

        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        settings = cls(**filtered)

        if not settings.anthropic_api_key:
            settings.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not settings.gemini_api_key:
            settings.gemini_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        return settings

    def save(self) -> None:
        """Persist settings to disk."""
        APP_SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def resolve_yolo_model_paths() -> list[Path]:
    """Return paths to YOLO speech-bubble models, downloading them if missing."""
    candidates: list[Path] = []
    dest_dir = DEFAULT_MODELS_DIR / "yolo"
    names = [
        ("yolov8m_seg-speech-bubble.pt", "kitsumed/yolov8m_seg-speech-bubble", "model.pt"),
        ("comic-speech-bubble-detector-yolov8m.pt", "ogkalu/comic-speech-bubble-detector-yolov8m", "comic-speech-bubble-detector.pt"),
    ]

    for filename, repo_id, hf_filename in names:
        target = dest_dir / filename
        if not target.is_file():
            from huggingface_hub import hf_hub_download

            dest_dir.mkdir(parents=True, exist_ok=True)
            downloaded = Path(hf_hub_download(repo_id=repo_id, filename=hf_filename, local_dir=str(dest_dir)))
            if downloaded != target and not target.exists():
                downloaded.replace(target)
        candidates.append(target)
    return candidates


def resolve_manga_ocr_path() -> str:
    """Return local path to manga-ocr weights if cached, else the Hugging Face repo ID."""
    local = DEFAULT_MODELS_DIR / "manga-ocr-base"
    if local.is_dir() and (local / "config.json").is_file():
        return str(local)
    return "kha-white/manga-ocr-base"


def resolve_comic_font_paths() -> list[Path]:
    """Return bundled clean/comic TTF/OTF font files if available."""
    fonts: list[Path] = []
    for folder_name in ("Roboto", "Comicka", "Komika Hand"):
        folder = _ASSETS_FONTS_DIR / folder_name
        if folder.is_dir():
            fonts.extend(sorted(folder.glob("*.ttf")))
            fonts.extend(sorted(folder.glob("*.otf")))
    return fonts
