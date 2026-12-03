"""Batch Japanese-to-English manga translation via Anthropic Claude and Google Gemini."""

from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from collections.abc import Callable

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert Japanese-to-English manga translator. "
    "You receive an ordered JSON object mapping bubble id strings to Japanese text from a single manga screen "
    "(already sorted in Japanese right-to-left reading order). "
    "Translate each item into natural, punchy, idiomatic manga English that fits comfortably inside its box. "
    "For sound effects (SFX), give a concise italicized-style cue like *bam* or *ding-dong*. "
    "Use surrounding items for pronoun/context continuity. "
    'Return ONLY a valid flat JSON object mapping each id string to its English translation: {"0": "...", "1": "..."} '
    "with every input id preserved."
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_MAX_HISTORY_ENTRIES = 12


def _format_history_prompt(history: list[tuple[str, str]] | None) -> str:
    """Format recent `(jp, en)` dialogue pairs into a compact read-only prompt block."""
    if not history:
        return ""
    lines: list[str] = []
    for jp, en in list(history)[-_MAX_HISTORY_ENTRIES:]:
        jp_clean = re.sub(r"\s+", " ", str(jp or "")).strip()
        en_clean = re.sub(r"\s+", " ", str(en or "")).strip()
        if not jp_clean:
            continue
        if en_clean:
            lines.append(f"[{jp_clean}] -> [{en_clean}]")
        else:
            lines.append(f"[{jp_clean}] -> (pending)")
    if not lines:
        return ""
    return "<RECENT_DIALOGUE_HISTORY>\n" + "\n".join(lines) + "\n</RECENT_DIALOGUE_HISTORY>"


def _build_system_prompt(
    context: str,
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Append user-supplied series/character/pronoun context and recent dialogue history."""
    parts = [_SYSTEM_PROMPT]
    cleaned = context.strip()
    if cleaned:
        parts.append(
            "User-provided series context & glossary (follow strictly for character names, genders, "
            "pronouns, honorifics, relationships, and tone):\n"
            f"{cleaned}"
        )
    history_block = _format_history_prompt(history)
    if history_block:
        parts.append(
            "Recent dialogue history (read-only reference ONLY for tone, pronouns, honorifics, "
            "and speaker continuity; do NOT translate or include these lines in your output — "
            'translate ONLY the numbered lines in the current request into {"0": "...", "1": "..."}):\n'
            f"{history_block}"
        )
    return "\n\n".join(parts)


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


def _build_user_payload(jp_texts: list[str]) -> str:
    """Encode ordered Japanese bubble lines as a compact `{id: jp}` JSON object."""
    return json.dumps({str(i): text for i, text in enumerate(jp_texts)}, ensure_ascii=False)


def _is_compact_map(obj: object) -> bool:
    return isinstance(obj, dict) and any(str(k).isdigit() for k in obj)


class _IncrementalJsonMapParser:
    """Incrementally extracts completed `\"<id>\": \"<text>\"` pairs from a JSON object stream."""

    def __init__(self) -> None:
        self._brace_depth = 0
        self._bracket_depth = 0
        self._in_string = False
        self._escape = False
        self._str_buf: list[str] = []
        self._pending_key: str | None = None
        self._expect_colon = False
        self._expect_value = False
        self._done = False
        self._emitted_ids: set[int] = set()

    def feed(self, chunk: str) -> list[tuple[int, str]]:
        """Consume a streamed text delta and return any newly completed `(id, text)` pairs."""
        if not chunk or self._done:
            return []

        ready: list[tuple[int, str]] = []
        for ch in chunk:
            if self._done:
                break

            if self._in_string:
                self._str_buf.append(ch)
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                    raw_literal = "".join(self._str_buf)
                    self._str_buf.clear()
                    try:
                        decoded = json.loads(raw_literal)
                    except json.JSONDecodeError:
                        decoded = raw_literal[1:-1]

                    if self._brace_depth == 1 and self._bracket_depth == 0:
                        if self._expect_value:
                            if self._pending_key is not None and self._pending_key.isdigit():
                                idx = int(self._pending_key)
                                if idx not in self._emitted_ids:
                                    self._emitted_ids.add(idx)
                                    ready.append((idx, str(decoded).strip()))
                            self._pending_key = None
                            self._expect_value = False
                        else:
                            self._pending_key = str(decoded)
                            self._expect_colon = True
                continue

            if ch == "{":
                if self._brace_depth == 1 and self._bracket_depth == 0 and self._expect_value:
                    self._pending_key = None
                    self._expect_value = False
                self._brace_depth += 1
            elif ch == "}":
                if self._brace_depth > 0:
                    self._brace_depth -= 1
                    if self._brace_depth == 0:
                        self._done = True
            elif self._brace_depth == 0:
                # Ignore any leading prose/fences before the outer JSON object begins
                continue
            elif ch == "[":
                if self._brace_depth == 1 and self._bracket_depth == 0 and self._expect_value:
                    self._pending_key = None
                    self._expect_value = False
                self._bracket_depth += 1
            elif ch == "]":
                if self._bracket_depth > 0:
                    self._bracket_depth -= 1
            elif ch == '"':
                self._in_string = True
                self._escape = False
                self._str_buf = ['"']
            elif self._brace_depth == 1 and self._bracket_depth == 0:
                if ch == ":" and self._expect_colon:
                    self._expect_colon = False
                    self._expect_value = True
                elif ch == ",":
                    self._pending_key = None
                    self._expect_colon = False
                    self._expect_value = False
                elif not ch.isspace() and self._expect_colon:
                    self._pending_key = None
                    self._expect_colon = False

        return ready


def _parse_json_translations(raw_text: str, count: int) -> list[str]:
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    decoder = json.JSONDecoder()
    first_err: json.JSONDecodeError | None = None
    fallback_data = None
    data = None

    # Scan for the first valid JSON object/array with raw_decode so trailing blocks or notes
    # (which previously caused `Extra data` via rfind) are cleanly ignored.
    idx = 0
    n = len(cleaned)
    while idx < n:
        obj_pos = cleaned.find("{", idx)
        arr_pos = cleaned.find("[", idx)
        candidates = [p for p in (obj_pos, arr_pos) if p != -1]
        if not candidates:
            break
        start = min(candidates)
        try:
            parsed, end = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError as exc:
            if first_err is None:
                first_err = exc
            idx = start + 1
            continue

        if _is_compact_map(parsed) or (
            isinstance(parsed, dict) and isinstance(parsed.get("translations"), list)
        ):
            data = parsed
            break
        if isinstance(parsed, list) and fallback_data is None:
            fallback_data = parsed
        elif isinstance(parsed, dict) and fallback_data is None:
            fallback_data = parsed
        idx = max(end, start + 1)

    if data is None:
        if fallback_data is not None:
            data = fallback_data
        elif first_err is not None:
            raise first_err
        else:
            raise TranslationError("Model returned unexpected JSON structure.")

    mapped: dict[int, str] = {}
    if isinstance(data, dict) and "translations" not in data:
        for k, v in data.items():
            if str(k).isdigit():
                mapped[int(k)] = str(v).strip()
        if mapped:
            return [mapped.get(i, "") for i in range(count)]

    items = data.get("translations", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise TranslationError("Model returned unexpected JSON structure.")

    for pos, entry in enumerate(items):
        if isinstance(entry, dict):
            idx = int(entry.get("id", pos))
            mapped[idx] = str(entry.get("en", "")).strip()
        elif isinstance(entry, str):
            mapped[pos] = entry.strip()

    return [mapped.get(i, "") for i in range(count)]


_VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")

_GEMINI_25_EFFORT_BUDGETS = {
    "low": 1024,
    "medium": 4096,
    "high": 8192,
    "xhigh": 12288,
    "max": 16384,
}


def _normalize_effort(effort: str) -> str:
    val = (effort or "medium").strip().lower()
    return val if val in _VALID_EFFORTS else "medium"


def _claude_thinking_payload(model: str, effort: str) -> tuple[dict, dict, int]:
    """Return `(thinking, output_config, max_tokens)` tailored to the Claude model family."""
    m = model.strip().lower()
    norm = _normalize_effort(effort)
    supports_max = "opus" in m or bool(re.search(r"(?:opus|sonnet|claude)-5", m))
    # `max` is supported on Opus 4.6+ and 5.x series; Haiku & 4.5/4.6 Sonnet cap at `high`
    if norm == "max" and not supports_max:
        norm = "high"
    elif norm == "xhigh" and "haiku" in m:
        norm = "high"
    return {"type": "adaptive"}, {"effort": norm}, 4096


def supports_temperature(provider: str, model: str) -> bool:
    """Return True if the selected model accepts explicit `temperature` when thinking is off."""
    m = (model or "").strip().lower()
    if provider == "gemini" and "hydrogen" in m:
        return False
    return True


def _gemini_thinking_config(model: str, thinking_enabled: bool, effort: str) -> tuple[dict | None, int]:
    """Return `(thinkingConfig, maxOutputTokens)` appropriate for Gemini 2.5 vs 3 vs 4 vs legacy."""
    m = model.strip().lower()
    norm = _normalize_effort(effort)

    # Legacy Gemini 1.5 / 2.0 do not support thinkingConfig
    if "1.5" in m or "2.0" in m:
        return None, 2048

    # Gemini 2.5 uses numeric `thinkingBudget`
    if "2.5" in m:
        if thinking_enabled:
            budget = _GEMINI_25_EFFORT_BUDGETS[norm]
            return {"thinkingBudget": budget}, max(4096, budget + 2048)
        # 2.5 Pro forbids thinkingBudget=0 (min 128); Flash / Flash-Lite support 0
        if "flash" in m:
            return {"thinkingBudget": 0}, 2048
        return None, 2048

    # Gemini 4 family uses `thinkingLevel` (`low`/`medium`/`high`/`xhigh`; `minimal` is rejected)
    if "gemini-4" in m:
        if thinking_enabled:
            if norm == "max":
                level = "high" if "carbon" in m else "xhigh"
            elif norm == "xhigh" and "carbon" in m:
                level = "high"
            else:
                level = norm
            return {"thinkingLevel": level}, 4096
        return {"thinkingLevel": "low"}, 2048

    # Gemini 3 family uses `thinkingLevel` (`minimal` supported on Flash)
    if thinking_enabled:
        level = "high" if norm in ("xhigh", "max") else norm
        return {"thinkingLevel": level}, 4096

    if "flash" in m:
        return {"thinkingLevel": "minimal"}, 2048
    return None, 2048


def _iter_sse_json_events(resp: httpx.Response):
    """Yield decoded JSON objects from `data:` lines of an SSE response."""
    for raw_line in resp.iter_lines():
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def _emit_missing_and_merge(
    streamed: dict[int, str],
    completed: list[str],
    count: int,
    on_bubble: Callable[[int, str], None],
) -> list[str]:
    """Emit any unstreamed non-empty bubbles and return the merged translation list."""
    for idx in range(count):
        text = completed[idx] if idx < len(completed) else ""
        if idx not in streamed and text:
            on_bubble(idx, text)
    return [
        streamed.get(i, completed[i] if i < len(completed) else "")
        for i in range(count)
    ]


def _post_json_request(
    url: str,
    body: dict,
    headers: dict[str, str],
    provider_label: str,
    timeout: float = 45.0,
) -> dict:
    """Execute a non-streaming JSON POST request and raise TranslationError on HTTP >= 400."""
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=body, headers=headers)
    if resp.status_code >= 400:
        raise TranslationError(f"{provider_label} API {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def _stream_json_translation(
    url: str,
    body: dict,
    headers: dict[str, str],
    extract_delta: Callable[[dict], str],
    count: int,
    on_bubble: Callable[[int, str], None],
    should_cancel: Callable[[], bool] | None,
    provider_label: str,
    fallback_fn: Callable[[], list[str]] | None = None,
) -> tuple[list[str], bool]:
    """Stream SSE chunks, emit completed `(id, text)` bubbles, and return `(translations, cancelled)`."""
    parser = _IncrementalJsonMapParser()
    raw_chunks: list[str] = []
    streamed: dict[int, str] = {}
    cancelled = False

    def _run_fallback(reason: Exception) -> tuple[list[str], bool]:
        if fallback_fn is None:
            raise reason
        logger.warning(
            "%s SSE stream failed (%s); falling back to non-streaming POST.",
            provider_label,
            reason,
        )
        fallback_results = fallback_fn()
        return _emit_missing_and_merge(streamed, fallback_results, count, on_bubble), False

    try:
        with httpx.Client(timeout=45.0) as client:
            with client.stream("POST", url, json=body, headers=headers) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    raise TranslationError(
                        f"{provider_label} API {resp.status_code}: {resp.text[:300]}"
                    )

                for event in _iter_sse_json_events(resp):
                    if should_cancel is not None and should_cancel():
                        cancelled = True
                        break
                    delta = extract_delta(event)
                    if not delta:
                        continue
                    raw_chunks.append(delta)
                    for idx, en_text in parser.feed(delta):
                        if 0 <= idx < count:
                            streamed[idx] = en_text
                            on_bubble(idx, en_text)
    except (httpx.TransportError, httpx.StreamError) as exc:
        if cancelled or (should_cancel is not None and should_cancel()):
            return [streamed.get(i, "") for i in range(count)], True
        return _run_fallback(exc)

    if cancelled or (should_cancel is not None and should_cancel()):
        return [streamed.get(i, "") for i in range(count)], True

    if len(streamed) == count:
        return [streamed[i] for i in range(count)], False

    try:
        parsed = _parse_json_translations("".join(raw_chunks), count)
    except (json.JSONDecodeError, TranslationError) as exc:
        return _run_fallback(exc)

    return _emit_missing_and_merge(streamed, parsed, count, on_bubble), False


def _extract_claude_sse_delta(event: dict) -> str:
    if event.get("type") != "content_block_delta":
        return ""
    delta = event.get("delta")
    if isinstance(delta, dict) and delta.get("type") == "text_delta":
        return str(delta.get("text", ""))
    return ""


def _extract_gemini_sse_delta(event: dict) -> str:
    candidates = event.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(
        str(p.get("text", "")) for p in parts if "text" in p and not p.get("thought")
    )


def _extract_llamacpp_sse_delta(event: dict) -> str:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    delta = choices[0].get("delta")
    if isinstance(delta, dict):
        return str(delta.get("content") or "")
    return ""


def normalize_llamacpp_base_url(base_url: str) -> str:
    """Normalize a user-provided llama.cpp server URL to its root origin/path."""
    cleaned = (base_url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1/models", "/v1"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    return cleaned.rstrip("/")


def fetch_llamacpp_models(base_url: str, api_key: str = "") -> list[str]:
    """Query an OpenAI-compatible llama.cpp `/v1/models` endpoint and return model IDs."""
    root = normalize_llamacpp_base_url(base_url)
    if not root:
        return []
    headers: dict[str, str] = {}
    if api_key.strip():
        headers["authorization"] = f"Bearer {api_key.strip()}"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{root}/v1/models", headers=headers)
        if resp.status_code >= 400:
            return []
        data = resp.json()
        models: list[str] = []
        for entry in data.get("data", []):
            mid = str(entry.get("id", "")).strip()
            if mid and mid not in models:
                models.append(mid)
        if not models:
            for entry in data.get("models", []):
                mid = str(entry.get("model") or entry.get("name") or "").strip()
                if mid and mid not in models:
                    models.append(mid)
        return models
    except Exception:
        return []


def _translate_claude(
    jp_texts: list[str],
    api_key: str,
    model: str,
    system_prompt: str,
    thinking_enabled: bool = False,
    thinking_effort: str = "medium",
    temperature: float | None = None,
    on_bubble: Callable[[int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[str], bool]:
    if not api_key.strip():
        raise TranslationError(
            "Anthropic API key is missing. Add it in Shiokaze settings."
        )

    body: dict = {
        "model": model.strip(),
        "max_tokens": 2048,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": _build_user_payload(jp_texts),
            }
        ],
    }
    if thinking_enabled:
        thinking_cfg, output_cfg, max_tok = _claude_thinking_payload(model, thinking_effort)
        body["thinking"] = thinking_cfg
        body["output_config"] = output_cfg
        body["max_tokens"] = max_tok
    elif temperature is not None:
        body["temperature"] = round(max(0.0, min(1.0, float(temperature))), 2)
    headers = {
        "x-api-key": api_key.strip(),
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    url = "https://api.anthropic.com/v1/messages"

    def _post_non_streaming() -> list[str]:
        data = _post_json_request(url, body, headers, "Claude", timeout=45.0)
        text_blocks = [
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ]
        raw_text = "\n".join(text_blocks)
        return _parse_json_translations(raw_text, len(jp_texts))

    if on_bubble is not None:
        return _stream_json_translation(
            url,
            {**body, "stream": True},
            headers,
            _extract_claude_sse_delta,
            len(jp_texts),
            on_bubble,
            should_cancel,
            "Claude",
            fallback_fn=_post_non_streaming,
        )

    return _post_non_streaming(), False


def _translate_gemini(
    jp_texts: list[str],
    api_key: str,
    model: str,
    system_prompt: str,
    thinking_enabled: bool = False,
    thinking_effort: str = "medium",
    temperature: float | None = None,
    on_bubble: Callable[[int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[str], bool]:
    if not api_key.strip():
        raise TranslationError(
            "Gemini API key is missing. Add it in Shiokaze settings."
        )

    model_id = model.strip()
    thinking_cfg, max_out = _gemini_thinking_config(model_id, thinking_enabled, thinking_effort)
    gen_cfg: dict = {
        "responseMimeType": "application/json",
        "maxOutputTokens": max_out,
    }
    if thinking_cfg is not None:
        gen_cfg["thinkingConfig"] = thinking_cfg
    if not thinking_enabled and temperature is not None and supports_temperature("gemini", model_id):
        gen_cfg["temperature"] = round(max(0.0, min(2.0, float(temperature))), 2)

    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": _build_user_payload(jp_texts)}],
            }
        ],
        "generationConfig": gen_cfg,
    }
    headers = {
        "x-goog-api-key": api_key.strip(),
        "content-type": "application/json",
    }

    def _post_non_streaming() -> list[str]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        data = _post_json_request(url, body, headers, "Gemini", timeout=45.0)
        candidates = data.get("candidates", [])
        if not candidates:
            raise TranslationError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        raw_text = "\n".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        return _parse_json_translations(raw_text, len(jp_texts))

    if on_bubble is not None:
        stream_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:streamGenerateContent?alt=sse"
        return _stream_json_translation(
            stream_url,
            body,
            headers,
            _extract_gemini_sse_delta,
            len(jp_texts),
            on_bubble,
            should_cancel,
            "Gemini",
            fallback_fn=_post_non_streaming,
        )

    return _post_non_streaming(), False


def _translate_llamacpp(
    jp_texts: list[str],
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    thinking_enabled: bool = False,
    temperature: float | None = None,
    on_bubble: Callable[[int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[str], bool]:
    root = normalize_llamacpp_base_url(base_url)
    if not root:
        raise TranslationError(
            "llama.cpp server URL is missing. Set it in Shiokaze settings."
        )

    model_id = (model or "").strip()
    if not model_id or model_id.lower() == "auto":
        discovered = fetch_llamacpp_models(root, api_key)
        model_id = discovered[0] if discovered else "default"

    body: dict = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _build_user_payload(jp_texts)},
        ],
        "max_tokens": 4096 if thinking_enabled else 2048,
        "response_format": {"type": "json_object"},
        # Disable Gemma/Qwen chat-template thinking unless explicitly enabled in UI
        "chat_template_kwargs": {"enable_thinking": bool(thinking_enabled)},
    }
    if not thinking_enabled and temperature is not None:
        body["temperature"] = round(max(0.0, min(2.0, float(temperature))), 2)

    headers = {"content-type": "application/json"}
    if api_key.strip():
        headers["authorization"] = f"Bearer {api_key.strip()}"

    url = f"{root}/v1/chat/completions"

    def _post_non_streaming() -> list[str]:
        data = _post_json_request(url, body, headers, "llama.cpp", timeout=60.0)
        choices = data.get("choices", [])
        if not choices:
            raise TranslationError("llama.cpp returned no choices.")
        raw_text = str(choices[0].get("message", {}).get("content") or "")
        return _parse_json_translations(raw_text, len(jp_texts))

    if on_bubble is not None:
        return _stream_json_translation(
            url,
            {**body, "stream": True},
            headers,
            _extract_llamacpp_sse_delta,
            len(jp_texts),
            on_bubble,
            should_cancel,
            "llama.cpp",
            fallback_fn=_post_non_streaming,
        )

    return _post_non_streaming(), False


def translate_bubbles(
    jp_texts: list[str],
    settings: Settings,
    on_bubble: Callable[[int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    history: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Translate ordered Japanese bubble transcripts to English using Claude, Gemini, or llama.cpp."""
    if not jp_texts:
        return []

    provider = settings.provider
    if provider == "claude":
        model = settings.claude_model
    elif provider == "gemini":
        model = settings.gemini_model
    else:
        model = settings.llamacpp_model
    context = settings.translation_context.strip()
    thinking_enabled = bool(settings.thinking_enabled)
    thinking_effort = _normalize_effort(settings.thinking_effort) if thinking_enabled else "off"
    effective_temp = (
        round(float(settings.temperature), 2)
        if (
            settings.temperature_enabled
            and not thinking_enabled
            and supports_temperature(provider, model)
        )
        else None
    )

    endpoint_scope = (
        normalize_llamacpp_base_url(settings.llamacpp_base_url)
        if provider == "llamacpp"
        else ""
    )
    normalized_history = tuple((str(j), str(e)) for j, e in (history or ()))
    cache_key = (
        provider,
        endpoint_scope,
        model,
        context,
        normalized_history,
        thinking_enabled,
        thinking_effort,
        effective_temp,
        tuple(jp_texts),
    )
    cached = _CACHE.get(cache_key)
    if cached is not None:
        if on_bubble is not None:
            for idx, en_text in enumerate(cached):
                if should_cancel is not None and should_cancel():
                    break
                on_bubble(idx, en_text)
        return cached

    system_prompt = _build_system_prompt(context, history=history)
    if provider == "claude":
        result, cancelled = _translate_claude(
            jp_texts,
            settings.anthropic_api_key,
            model,
            system_prompt,
            thinking_enabled=thinking_enabled,
            thinking_effort=thinking_effort,
            temperature=effective_temp,
            on_bubble=on_bubble,
            should_cancel=should_cancel,
        )
    elif provider == "gemini":
        result, cancelled = _translate_gemini(
            jp_texts,
            settings.gemini_api_key,
            model,
            system_prompt,
            thinking_enabled=thinking_enabled,
            thinking_effort=thinking_effort,
            temperature=effective_temp,
            on_bubble=on_bubble,
            should_cancel=should_cancel,
        )
    elif provider == "llamacpp":
        result, cancelled = _translate_llamacpp(
            jp_texts,
            settings.llamacpp_base_url,
            settings.llamacpp_api_key,
            model,
            system_prompt,
            thinking_enabled=thinking_enabled,
            temperature=effective_temp,
            on_bubble=on_bubble,
            should_cancel=should_cancel,
        )
    else:
        raise TranslationError(f"Unsupported provider: {provider}")

    if not cancelled:
        _CACHE.put(cache_key, result)
    return result
