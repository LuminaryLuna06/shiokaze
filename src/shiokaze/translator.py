"""Batch Japanese-to-English manga translation via Anthropic Claude and Google Gemini."""
from __future__ import annotations

import json
import re
from collections import OrderedDict

import httpx

from .config import Settings

_SYSTEM_PROMPT = (
    "You are an expert Japanese-to-English manga translator. "
    "You receive an ordered JSON list of speech bubbles, narration boxes, and floating/SFX text from a single manga screen "
    "(already sorted in Japanese right-to-left reading order). "
    "Translate each item into natural, punchy, idiomatic manga English that fits comfortably inside its box. "
    "For sound effects (SFX), give a concise italicized-style cue like *bam* or *ding-dong*. "
    "Use surrounding items for pronoun/context continuity. "
    "Return ONLY valid JSON matching: "
    '{"translations": [{"id": 0, "en": "..."}]} with every input id preserved.'
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _build_system_prompt(context: str) -> str:
    """Append user-supplied series/character/pronoun context to the base system prompt."""
    cleaned = context.strip()
    if not cleaned:
        return _SYSTEM_PROMPT
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        "User-provided series context & glossary (follow strictly for character names, genders, "
        "pronouns, honorifics, relationships, and tone):\n"
        f"{cleaned}"
    )


class TranslationError(RuntimeError):
    """Raised when translation fails due to configuration or API errors."""


class TranslationCache:
    """Bounded LRU cache avoiding duplicate API calls for unchanged bubble text."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max = max_entries
        self._store: OrderedDict[tuple, list[str]] = OrderedDict()

    def get(self, key: tuple) -> list[str] | None:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, key: tuple, value: list[str]) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._max:
            self._store.popitem(last=False)


_CACHE = TranslationCache()


def _parse_json_translations(raw_text: str, count: int) -> list[str]:
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    # Extract first JSON object or array if surrounding prose appeared
    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    if obj_start != -1 and (arr_start == -1 or obj_start < arr_start):
        cleaned = cleaned[obj_start : cleaned.rfind("}") + 1]
    elif arr_start != -1:
        cleaned = cleaned[arr_start : cleaned.rfind("]") + 1]

    data = json.loads(cleaned)
    items = data.get("translations", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise TranslationError("Model returned unexpected JSON structure.")

    mapped: dict[int, str] = {}
    for pos, entry in enumerate(items):
        if isinstance(entry, dict):
            idx = int(entry.get("id", pos))
            mapped[idx] = str(entry.get("en", "")).strip()
        elif isinstance(entry, str):
            mapped[pos] = entry.strip()

    return [mapped.get(i, "") for i in range(count)]


def _translate_claude(
    jp_texts: list[str],
    api_key: str,
    model: str,
    system_prompt: str,
) -> list[str]:
    if not api_key.strip():
        raise TranslationError("Anthropic API key is missing. Add it in Shiokaze settings.")

    payload_items = [{"id": i, "jp": text} for i, text in enumerate(jp_texts)]
    body = {
        "model": model.strip(),
        "max_tokens": 2048,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": json.dumps({"bubbles": payload_items}, ensure_ascii=False),
            }
        ],
    }
    headers = {
        "x-api-key": api_key.strip(),
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    with httpx.Client(timeout=45.0) as client:
        resp = client.post("https://api.anthropic.com/v1/messages", json=body, headers=headers)

    if resp.status_code >= 400:
        raise TranslationError(f"Claude API {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    text_blocks = [
        block.get("text", "")
        for block in data.get("content", [])
        if block.get("type") == "text"
    ]
    raw_text = "\n".join(text_blocks)
    return _parse_json_translations(raw_text, len(jp_texts))


def _translate_gemini(
    jp_texts: list[str],
    api_key: str,
    model: str,
    system_prompt: str,
) -> list[str]:
    if not api_key.strip():
        raise TranslationError("Gemini API key is missing. Add it in Shiokaze settings.")

    payload_items = [{"id": i, "jp": text} for i, text in enumerate(jp_texts)]
    model_id = model.strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": json.dumps({"bubbles": payload_items}, ensure_ascii=False)}],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": 2048,
        },
    }
    headers = {
        "x-goog-api-key": api_key.strip(),
        "content-type": "application/json",
    }

    with httpx.Client(timeout=45.0) as client:
        resp = client.post(url, json=body, headers=headers)

    if resp.status_code >= 400:
        raise TranslationError(f"Gemini API {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise TranslationError("Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    raw_text = "\n".join(p.get("text", "") for p in parts if "text" in p)
    return _parse_json_translations(raw_text, len(jp_texts))


def translate_bubbles(jp_texts: list[str], settings: Settings) -> list[str]:
    """Translate ordered Japanese bubble transcripts to English using Claude or Gemini."""
    if not jp_texts:
        return []

    provider = settings.provider
    model = settings.claude_model if provider == "claude" else settings.gemini_model
    context = settings.translation_context.strip()
    cache_key = (provider, model, context, tuple(jp_texts))
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    system_prompt = _build_system_prompt(context)
    if provider == "claude":
        result = _translate_claude(jp_texts, settings.anthropic_api_key, model, system_prompt)
    elif provider == "gemini":
        result = _translate_gemini(jp_texts, settings.gemini_api_key, model, system_prompt)
    else:
        raise TranslationError(f"Unsupported provider: {provider}")

    _CACHE.put(cache_key, result)
    return result
