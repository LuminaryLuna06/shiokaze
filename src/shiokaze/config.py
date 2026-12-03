"""Configuration, model path discovery, and persistent user settings for Shiokaze."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

ProviderName = Literal["claude", "gemini", "llamacpp"]

APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Shiokaze"
SETTINGS_PATH = APP_SUPPORT_DIR / "settings.json"
DEFAULT_MODELS_DIR = APP_SUPPORT_DIR / "models"
DEFAULT_LLAMACPP_BASE_URL = "https://conv.shore-keeper.com"

_ASSETS_FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"


@dataclass
class Settings:
    """User-configurable settings persisted to Application Support."""

    provider: ProviderName = "claude"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    llamacpp_api_key: str = ""
    llamacpp_base_url: str = DEFAULT_LLAMACPP_BASE_URL
    claude_model: str = "claude-sonnet-4-6"
    gemini_model: str = "gemini-2.5-flash"
    llamacpp_model: str = ""
    thinking_enabled: bool = False
    thinking_effort: str = "medium"
    temperature_enabled: bool = False
    temperature: float = 0.2
    live_interval_ms: int = 750
    bubble_confidence: float = 0.30
    hide_from_capture: bool = True
    always_on_top: bool = True
    hide_bubble_on_hover: bool = True
    split_two_page_spread: bool = True
    translation_context: str = ""
    region: list[int] | None = (
        None  # [left, top, width, height] in logical points, or None for full screen
    )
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
            settings.gemini_api_key = os.environ.get(
                "GEMINI_API_KEY"
            ) or os.environ.get("GOOGLE_API_KEY", "")
        if not settings.llamacpp_api_key:
            settings.llamacpp_api_key = os.environ.get("LLAMACPP_API_KEY", "")
        if not settings.llamacpp_base_url:
            settings.llamacpp_base_url = DEFAULT_LLAMACPP_BASE_URL
        return settings

    def save(self) -> None:
        """Persist settings to disk with owner-only permissions (0o600)."""
        APP_SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        os.chmod(SETTINGS_PATH, 0o600)


def resolve_detector_model_id() -> str:
    """Return local path to RT-DETR comic text & bubble detector if cached, else HF repo ID."""
    local = DEFAULT_MODELS_DIR / "comic-text-and-bubble-detector"
    if local.is_dir() and (local / "config.json").is_file():
        return str(local)
    return "ogkalu/comic-text-and-bubble-detector"


def resolve_panel_detector_model_id() -> str:
    """Return local path to Koharu YOLO26s comic layout model if cached, else HF repo ID."""
    local = DEFAULT_MODELS_DIR / "comic-layout-yolo26s"
    if local.is_dir() and (local / "config.json").is_file():
        return str(local)
    return "mayocream/comic-layout-yolo26s"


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
