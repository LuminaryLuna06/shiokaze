"""Unit and local MPS pipeline tests for Shiokaze."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont, QFontMetricsF
from PySide6.QtWidgets import QApplication

import shiokaze.config as config_mod
from shiokaze.app import ShiokazeWindow
from shiokaze.config import Settings
from shiokaze.macos_window import IS_MAC, _ns_window
from shiokaze.overlay import BubbleOverlay, BubbleOverlayItem, _hyphenate_long_words
from shiokaze.page_cache import PageCache
from shiokaze.pipeline import (
    BubblePipeline,
    DetectedBubble,
    _sample_bubble_colors,
    _sort_manga_rtl,
    detect_panels,
    detect_spread_split,
    sort_bubbles_with_panels,
    sort_panels_xy_rtl,
)
from shiokaze.translator import (
    _CACHE,
    TranslationCache,
    _IncrementalJsonMapParser,
    _parse_json_translations,
    normalize_llamacpp_base_url,
    translate_bubbles,
)


class TestTranslator(unittest.TestCase):
    def test_parse_json_variants(self) -> None:
        compact = '```json\n{"1": "Run!", "0": "Hey!"}\n```'
        self.assertEqual(_parse_json_translations(compact, 2), ["Hey!", "Run!"])

        compact_extra = '{"0": "Hi!"}\n\n{"0": "Duplicate"}\nNote: {ignored}'
        self.assertEqual(_parse_json_translations(compact_extra, 1), ["Hi!"])

        raw = '```json\n{"translations": [{"id": 0, "en": "Hey!"}, {"id": 1, "en": "Run!"}]}\n```'
        self.assertEqual(_parse_json_translations(raw, 2), ["Hey!", "Run!"])

        noisy = 'Here you go:\n{"translations": [{"id": 1, "en": "Second"}, {"id": 0, "en": "First"}]}\nDone.'
        self.assertEqual(_parse_json_translations(noisy, 2), ["First", "Second"])

        # Extra JSON object or trailing braced note on subsequent lines must not raise Extra data
        extra_obj = '{"translations": [{"id": 0, "en": "Hey!"}]}\n\n{"translations": [{"id": 0, "en": "Duplicate"}]}'
        self.assertEqual(_parse_json_translations(extra_obj, 1), ["Hey!"])

        trailing_brace = '{"translations": [{"id": 0, "en": "Run!"}]}\n\nNote: {keep short}'
        self.assertEqual(_parse_json_translations(trailing_brace, 1), ["Run!"])

        leading_bracket = '[Note] Translation:\n{"translations": [{"id": 0, "en": "Wait"}]}'
        self.assertEqual(_parse_json_translations(leading_bracket, 1), ["Wait"])

    def test_claude_payload_omits_deprecated_temperature(self) -> None:
        captured_payloads = []

        class FakeResp:
            status_code = 200
            text = ""

            def json(self):
                return {"content": [{"type": "text", "text": '{"0":"Hello!"}'}]}

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, json=None, headers=None):
                captured_payloads.append((url, json, headers))
                return FakeResp()

        settings = Settings(provider="claude", anthropic_api_key="sk-ant-test", claude_model="claude-sonnet-4-6")
        with patch("shiokaze.translator.httpx.Client", FakeClient):
            out = translate_bubbles(["こんにちは"], settings)

        self.assertEqual(out, ["Hello!"])
        self.assertEqual(len(captured_payloads), 1)
        _url, body, _headers = captured_payloads[0]
        self.assertNotIn("temperature", body)
        self.assertEqual(body["model"], "claude-sonnet-4-6")
        self.assertEqual(body["messages"][0]["content"], '{"0": "こんにちは"}')

    def test_cache_lru(self) -> None:
        cache = TranslationCache(max_entries=2)
        cache.put(("a",), ["1"])
        cache.put(("b",), ["2"])
        self.assertEqual(cache.get(("a",)), ["1"])
        cache.put(("c",), ["3"])
        self.assertIsNone(cache.get(("b",)))
        self.assertEqual(cache.get(("a",)), ["1"])

    def test_translation_context_injected_and_cache_isolated(self) -> None:
        captured_payloads = []

        class FakeResp:
            status_code = 200
            text = ""

            def json(self):
                return {"content": [{"type": "text", "text": '{"translations":[{"id":0,"en":"She is fine."}]}'}]}

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, json=None, headers=None):
                captured_payloads.append(json)
                return FakeResp()

        _CACHE._store.clear()
        base = Settings(
            provider="claude",
            anthropic_api_key="sk-ant-test",
            claude_model="claude-sonnet-4-6",
            translation_context="Akira is female (she/her).",
        )
        with patch("shiokaze.translator.httpx.Client", FakeClient):
            out1 = translate_bubbles(["アキラは大丈夫"], base)
            self.assertEqual(out1, ["She is fine."])
            self.assertIn("Akira is female (she/her).", captured_payloads[0]["system"])

            # Updating context must bypass cache and include the new guidance
            updated = Settings(
                provider="claude",
                anthropic_api_key="sk-ant-test",
                claude_model="claude-sonnet-4-6",
                translation_context="Akira is male (he/him).",
            )
            translate_bubbles(["アキラは大丈夫"], updated)
            self.assertEqual(len(captured_payloads), 2)
            self.assertIn("Akira is male (he/him).", captured_payloads[1]["system"])

    def test_thinking_and_temperature_payloads_for_claude_and_gemini(self) -> None:
        captured_calls = []

        class FakeResp:
            def __init__(self, payload):
                self.status_code = 200
                self.text = ""
                self._payload = payload

            def json(self):
                return self._payload

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, json=None, headers=None):
                captured_calls.append((url, json))
                if "anthropic" in url:
                    return FakeResp(
                        {"content": [{"type": "text", "text": '{"translations":[{"id":0,"en":"Done"}]}'}]}
                    )
                return FakeResp(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"thought": True, "text": "Reasoning draft {not json"},
                                        {"text": '{"translations":[{"id":0,"en":"Done"}]}'},
                                    ]
                                }
                            }
                        ]
                    }
                )

        _CACHE._store.clear()
        with patch("shiokaze.translator.httpx.Client", FakeClient):
            # 1. Claude Sonnet 5.5 with Thinking ON uses adaptive + output_config.effort and omits temperature
            s1 = Settings(
                provider="claude",
                anthropic_api_key="sk-ant-test",
                claude_model="claude-sonnet-5-5",
                thinking_enabled=True,
                thinking_effort="medium",
                temperature_enabled=True,
                temperature=0.35,
            )
            translate_bubbles(["テスト"], s1)
            body1 = captured_calls[-1][1]
            self.assertEqual(body1["thinking"], {"type": "adaptive"})
            self.assertEqual(body1["output_config"], {"effort": "medium"})
            self.assertEqual(body1["max_tokens"], 4096)
            self.assertNotIn("temperature", body1)

            # 2. Claude Haiku 4.5 caps "max" effort safely to "high"
            s2 = Settings(
                provider="claude",
                anthropic_api_key="sk-ant-test",
                claude_model="claude-haiku-4-5",
                thinking_enabled=True,
                thinking_effort="max",
            )
            translate_bubbles(["テスト"], s2)
            self.assertEqual(captured_calls[-1][1]["output_config"], {"effort": "high"})

            # 3. Claude with Thinking OFF and Temperature ON sends temperature
            s3 = Settings(
                provider="claude",
                anthropic_api_key="sk-ant-test",
                claude_model="claude-sonnet-4-6",
                thinking_enabled=False,
                temperature_enabled=True,
                temperature=0.35,
            )
            translate_bubbles(["テスト"], s3)
            body3 = captured_calls[-1][1]
            self.assertNotIn("thinking", body3)
            self.assertNotIn("output_config", body3)
            self.assertEqual(body3["temperature"], 0.35)

            # 4. Gemini 3 Flash uses thinkingLevel="high" and strips thought parts
            s4 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-3-flash-preview",
                thinking_enabled=True,
                thinking_effort="high",
                temperature_enabled=True,
                temperature=0.4,
            )
            out4 = translate_bubbles(["テスト"], s4)
            self.assertEqual(out4, ["Done"])
            cfg4 = captured_calls[-1][1]["generationConfig"]
            self.assertEqual(cfg4["thinkingConfig"], {"thinkingLevel": "high"})
            self.assertNotIn("temperature", cfg4)

            # 5. Gemini 3 Flash with Thinking OFF uses thinkingLevel="minimal" + temperature
            s5 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-3-flash-preview",
                thinking_enabled=False,
                temperature_enabled=True,
                temperature=1.2,
            )
            translate_bubbles(["テスト"], s5)
            cfg5 = captured_calls[-1][1]["generationConfig"]
            self.assertEqual(cfg5["thinkingConfig"], {"thinkingLevel": "minimal"})
            self.assertEqual(cfg5["temperature"], 1.2)

            # 6. Gemini 2.5 Flash maps effort to thinkingBudget when ON, 0 when OFF
            s6 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-2.5-flash",
                thinking_enabled=True,
                thinking_effort="medium",
            )
            translate_bubbles(["テスト"], s6)
            self.assertEqual(
                captured_calls[-1][1]["generationConfig"]["thinkingConfig"],
                {"thinkingBudget": 4096},
            )

            s7 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-2.5-flash",
                thinking_enabled=False,
                temperature_enabled=True,
                temperature=0.4,
            )
            translate_bubbles(["テスト"], s7)
            cfg7 = captured_calls[-1][1]["generationConfig"]
            self.assertEqual(cfg7["thinkingConfig"], {"thinkingBudget": 0})
            self.assertEqual(cfg7["temperature"], 0.4)

            # 7. Gemini 2.5 Pro with Thinking OFF omits thinkingBudget=0; Gemini 2.0 omits thinkingConfig
            s8 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-2.5-pro",
                thinking_enabled=False,
                temperature_enabled=True,
                temperature=0.25,
            )
            translate_bubbles(["テスト"], s8)
            cfg8 = captured_calls[-1][1]["generationConfig"]
            self.assertNotIn("thinkingConfig", cfg8)
            self.assertEqual(cfg8["temperature"], 0.25)

            s9 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-2.0-flash",
                thinking_enabled=True,
                thinking_effort="high",
            )
            translate_bubbles(["テスト"], s9)
            self.assertNotIn("thinkingConfig", captured_calls[-1][1]["generationConfig"])

            # 8. Gemini 4 Hydrogen: uses xhigh for "max", "low" when thinking OFF (never minimal), omits temperature
            s10 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-4-hydrogen",
                thinking_enabled=True,
                thinking_effort="max",
                temperature_enabled=True,
                temperature=0.5,
            )
            translate_bubbles(["テスト"], s10)
            cfg10 = captured_calls[-1][1]["generationConfig"]
            self.assertEqual(cfg10["thinkingConfig"], {"thinkingLevel": "xhigh"})
            self.assertNotIn("temperature", cfg10)

            s11 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-4-hydrogen",
                thinking_enabled=False,
                temperature_enabled=True,
                temperature=0.5,
            )
            translate_bubbles(["テスト"], s11)
            cfg11 = captured_calls[-1][1]["generationConfig"]
            self.assertEqual(cfg11["thinkingConfig"], {"thinkingLevel": "low"})
            self.assertNotIn("temperature", cfg11)

            # 9. Gemini 3.8 Flash: supports minimal when OFF + temperature
            s12 = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-3.8-flash",
                thinking_enabled=False,
                temperature_enabled=True,
                temperature=0.7,
            )
            translate_bubbles(["テスト"], s12)
            cfg12 = captured_calls[-1][1]["generationConfig"]
            self.assertEqual(cfg12["thinkingConfig"], {"thinkingLevel": "minimal"})
            self.assertEqual(cfg12["temperature"], 0.7)

    def test_incremental_json_map_parser(self) -> None:
        parser = _IncrementalJsonMapParser()
        chunks = [
            '```json\n{"0": "Glad',
            'ly!", "1": "Wait',
            '\\"here\\"\\nnow", "2": "Go!"}',
            '\n```\n{"0": "Duplicate"}',
        ]
        emitted: list[tuple[int, str]] = []
        per_step: list[list[tuple[int, str]]] = []
        for ch in chunks:
            got = parser.feed(ch)
            per_step.append(got)
            emitted.extend(got)

        self.assertEqual(per_step[0], [])
        self.assertEqual(per_step[1], [(0, "Gladly!")])
        self.assertEqual(per_step[2], [(1, 'Wait"here"\nnow'), (2, "Go!")])
        self.assertEqual(per_step[3], [])
        self.assertEqual(emitted, [(0, "Gladly!"), (1, 'Wait"here"\nnow'), (2, "Go!")])

    def test_streaming_claude_and_gemini_sse(self) -> None:
        _CACHE._store.clear()
        stream_requests = []

        class FakeStreamResp:
            def __init__(self, lines: list[str]) -> None:
                self.status_code = 200
                self.text = ""
                self._lines = lines

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                return iter(self._lines)

        class FakeStreamClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method, url, json=None, headers=None):
                stream_requests.append((method, url, json))
                if "anthropic" in url:
                    lines = [
                        'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hmm"}}',
                        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"0\\": \\"Hey"}}',
                        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"!\\", \\"1\\": \\"Run!\\"}"}}',
                        "data: [DONE]",
                    ]
                else:
                    lines = [
                        'data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"plan"}]}}]}',
                        'data: {"candidates":[{"content":{"parts":[{"text":"{\\"0\\": \\"Yo!\\","}]}}]}',
                        'data: {"candidates":[{"content":{"parts":[{"text":" \\"1\\": \\"Go!\\"}"}]}}]}',
                    ]
                return FakeStreamResp(lines)

        with patch("shiokaze.translator.httpx.Client", FakeStreamClient):
            claude_seen: list[tuple[int, str]] = []
            s_claude = Settings(
                provider="claude",
                anthropic_api_key="sk-ant-test",
                claude_model="claude-sonnet-4-6",
                thinking_enabled=True,
            )
            res_c = translate_bubbles(
                ["おい", "逃げろ"],
                s_claude,
                on_bubble=lambda i, t: claude_seen.append((i, t)),
            )
            self.assertEqual(res_c, ["Hey!", "Run!"])
            self.assertEqual(claude_seen, [(0, "Hey!"), (1, "Run!")])
            self.assertTrue(stream_requests[0][2]["stream"])

            # Cached second call replays via on_bubble without hitting network
            cached_seen: list[tuple[int, str]] = []
            res_cached = translate_bubbles(
                ["おい", "逃げろ"],
                s_claude,
                on_bubble=lambda i, t: cached_seen.append((i, t)),
            )
            self.assertEqual(res_cached, ["Hey!", "Run!"])
            self.assertEqual(cached_seen, [(0, "Hey!"), (1, "Run!")])
            self.assertEqual(len(stream_requests), 1)

            gemini_seen: list[tuple[int, str]] = []
            s_gemini = Settings(
                provider="gemini",
                gemini_api_key="gm-test",
                gemini_model="gemini-3-flash-preview",
            )
            res_g = translate_bubbles(
                ["よっ", "行くぞ"],
                s_gemini,
                on_bubble=lambda i, t: gemini_seen.append((i, t)),
            )
            self.assertEqual(res_g, ["Yo!", "Go!"])
            self.assertEqual(gemini_seen, [(0, "Yo!"), (1, "Go!")])
            self.assertIn("streamGenerateContent?alt=sse", stream_requests[1][1])

            # Mid-stream cancellation must stop early and not populate translation cache
            cancel_flag = {"stop": False}
            cancelled_seen: list[tuple[int, str]] = []

            def on_b_cancel(i: int, t: str) -> None:
                cancelled_seen.append((i, t))
                cancel_flag["stop"] = True

            res_cancel = translate_bubbles(
                ["A", "B"],
                s_gemini,
                on_bubble=on_b_cancel,
                should_cancel=lambda: cancel_flag["stop"],
            )
            self.assertEqual(cancelled_seen, [(0, "Yo!")])
            self.assertEqual(res_cancel, ["Yo!", ""])
            # Subsequent uncancelled call must still hit stream rather than incomplete cache
            res_uncancelled = translate_bubbles(
                ["A", "B"],
                s_gemini,
                on_bubble=lambda _i, _t: None,
            )
            self.assertEqual(res_uncancelled, ["Yo!", "Go!"])
            self.assertEqual(len(stream_requests), 4)

    def test_llamacpp_payload_and_sse_streaming(self) -> None:
        self.assertEqual(
            normalize_llamacpp_base_url("https://conv.shore-keeper.com/v1/chat/completions"),
            "https://conv.shore-keeper.com",
        )
        _CACHE._store.clear()
        calls = []

        class FakeResp:
            def __init__(self, payload: dict) -> None:
                self.status_code = 200
                self.text = ""
                self._payload = payload

            def json(self):
                return self._payload

        class FakeStreamResp:
            status_code = 200
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                return iter(
                    [
                        'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}',
                        'data: {"choices":[{"delta":{"content":"{\\"0\\": \\"Sure!\\","}}]}',
                        'data: {"choices":[{"delta":{"content":" \\"1\\": \\"Go!\\"}"}}]}',
                        "data: [DONE]",
                    ]
                )

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, headers=None):
                calls.append(("GET", url, headers))
                return FakeResp({"data": [{"id": "gemma4-12b.gguf"}]})

            def post(self, url, json=None, headers=None):
                calls.append(("POST", url, json, headers))
                return FakeResp({"choices": [{"message": {"content": '{"0": "Hi!", "1": "Run!"}'}}]})

            def stream(self, method, url, json=None, headers=None):
                calls.append(("STREAM", url, json, headers))
                return FakeStreamResp()

        s_local = Settings(
            provider="llamacpp",
            llamacpp_base_url="https://conv.shore-keeper.com/",
            llamacpp_model="",
            thinking_enabled=False,
            temperature_enabled=True,
            temperature=0.25,
        )
        with patch("shiokaze.translator.httpx.Client", FakeClient):
            out = translate_bubbles(["やあ", "走れ"], s_local)
            self.assertEqual(out, ["Hi!", "Run!"])
            self.assertEqual(calls[0][1], "https://conv.shore-keeper.com/v1/models")
            self.assertEqual(calls[1][1], "https://conv.shore-keeper.com/v1/chat/completions")
            self.assertEqual(calls[1][2]["model"], "gemma4-12b.gguf")
            self.assertEqual(calls[1][2]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(calls[1][2]["temperature"], 0.25)

            seen_stream: list[tuple[int, str]] = []
            s_stream = Settings(
                provider="llamacpp",
                llamacpp_base_url="https://conv.shore-keeper.com",
                llamacpp_model="gemma4-12b.gguf",
                llamacpp_api_key="tok-123",
                thinking_enabled=True,
            )
            out_s = translate_bubbles(
                ["いいよ", "行こう"],
                s_stream,
                on_bubble=lambda i, t: seen_stream.append((i, t)),
            )
            self.assertEqual(out_s, ["Sure!", "Go!"])
            self.assertEqual(seen_stream, [(0, "Sure!"), (1, "Go!")])
            self.assertTrue(calls[2][2]["stream"])
            self.assertEqual(calls[2][2]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(calls[2][3]["authorization"], "Bearer tok-123")

    def test_dialogue_history_prompt_and_cache_isolation(self) -> None:
        calls: list[dict] = []

        class FakeResponse:
            status_code = 200

            def __init__(self, payload: dict) -> None:
                self._payload = payload

            def json(self) -> dict:
                return self._payload

        class FakeClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

            def stream(self, method: str, url: str, json: dict, headers: dict):
                raise RuntimeError("unused in no-callback mode")

            def post(self, url: str, json: dict, headers: dict):
                calls.append(json)
                idx = len(calls)
                return FakeResponse(
                    {
                        "choices": [
                            {"message": {"content": f'{{"0": "Line {idx}"}}'}}
                        ]
                    }
                )

        s = Settings(
            provider="llamacpp",
            llamacpp_base_url="http://localhost:8080",
            llamacpp_model="gemma",
        )
        with patch("shiokaze.translator._CACHE", TranslationCache()), patch(
            "shiokaze.translator.httpx.Client", FakeClient
        ):
            out1 = translate_bubbles(["うん"], s, history=[("大丈夫？", "Are you okay?")])
            out2 = translate_bubbles(["うん"], s, history=[("大丈夫？", "Are you okay?")])
            out3 = translate_bubbles(["うん"], s, history=[("待って", "")])

        self.assertEqual(out1, ["Line 1"])
        self.assertEqual(out2, ["Line 1"])
        self.assertEqual(out3, ["Line 2"])
        self.assertEqual(len(calls), 2)
        self.assertIn("[大丈夫？] -> [Are you okay?]", calls[0]["messages"][0]["content"])
        self.assertIn("[待って] -> (pending)", calls[1]["messages"][0]["content"])

    def test_sse_network_error_falls_back_to_non_streaming_post(self) -> None:
        import httpx as _httpx

        post_calls: list[dict] = []

        class BrokenStreamResponse:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

            def iter_lines(self):
                yield 'data: {"choices": [{"delta": {"content": "{\\"0\\": \\"Hey!\\","}}]}'
                raise _httpx.ReadError("stream interrupted")

        class FakePostResponse:
            status_code = 200

            def json(self) -> dict:
                return {"choices": [{"message": {"content": '{"0": "Hey!", "1": "Run!"}'}}]}

        class FakeClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

            def stream(self, method: str, url: str, json: dict, headers: dict):
                return BrokenStreamResponse()

            def post(self, url: str, json: dict, headers: dict):
                post_calls.append(json)
                return FakePostResponse()

        s = Settings(
            provider="llamacpp",
            llamacpp_base_url="http://localhost:8080",
            llamacpp_model="gemma",
        )
        emitted: list[tuple[int, str]] = []
        with patch("shiokaze.translator._CACHE", TranslationCache()), patch(
            "shiokaze.translator.httpx.Client", FakeClient
        ):
            out = translate_bubbles(
                ["おい", "逃げろ"],
                s,
                on_bubble=lambda idx, text: emitted.append((idx, text)),
            )

        self.assertEqual(out, ["Hey!", "Run!"])
        # Bubble 0 streamed before ReadError; fallback emitted only bubble 1
        self.assertEqual(emitted, [(0, "Hey!"), (1, "Run!")])
        self.assertEqual(len(post_calls), 1)
        self.assertNotIn("stream", post_calls[0])

        # Cancellation must suppress fallback even on stream failure
        post_calls.clear()
        with patch("shiokaze.translator._CACHE", TranslationCache()), patch(
            "shiokaze.translator.httpx.Client", FakeClient
        ):
            cancelled_out = translate_bubbles(
                ["おい", "逃げろ"],
                s,
                on_bubble=lambda idx, text: None,
                should_cancel=lambda: True,
            )
        self.assertEqual(cancelled_out, ["", ""])
        self.assertEqual(len(post_calls), 0)


class TestSettingsAndWindow(unittest.TestCase):
    def test_settings_round_trip_context_and_always_on_top(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ):
                s = Settings(always_on_top=False, translation_context="Ren = male; Yuki = senpai")
                s.save()
                self.assertEqual(os.stat(settings_file).st_mode & 0o777, 0o600)
                loaded = Settings.load()
                self.assertFalse(loaded.always_on_top)
                self.assertEqual(loaded.translation_context, "Ren = male; Yuki = senpai")

    def test_window_light_theme_floating_and_context_ui(self) -> None:
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    self.assertIn("#f7fafd", win.styleSheet())
                    self.assertTrue(bool(win.windowFlags() & Qt.WindowStaysOnTopHint))
                    self.assertTrue(win.always_on_top_check.isChecked())

                    win.context_input.setPlainText("Hero = male, formal speech")
                    win._save_settings_from_ui()
                    self.assertEqual(Settings.load().translation_context, "Hero = male, formal speech")

                    win.always_on_top_check.setChecked(False)
                    self.assertFalse(bool(win.windowFlags() & Qt.WindowStaysOnTopHint))
                    self.assertFalse(Settings.load().always_on_top)

                    self.assertTrue(win.hover_hide_check.isChecked())
                    win.hover_hide_check.setChecked(False)
                    self.assertFalse(win.overlay.hide_on_hover)
                    self.assertFalse(Settings.load().hide_bubble_on_hover)

                    # Compact toggle collapses setup container and key toggle reveals password
                    win.setup_toggle_btn.setChecked(True)
                    self.assertTrue(win.setup_container.isHidden())
                    win.setup_toggle_btn.setChecked(False)
                    self.assertFalse(win.setup_container.isHidden())

                    win.toggle_key_btn.setChecked(True)
                    self.assertEqual(win.api_key_input.echoMode(), win.api_key_input.EchoMode.Normal)
                    win.toggle_key_btn.setChecked(False)
                    self.assertEqual(win.api_key_input.echoMode(), win.api_key_input.EchoMode.Password)

                    # Thinking OFF enables Temperature; Thinking ON forces Temperature OFF & disabled
                    self.assertFalse(win.thinking_check.isChecked())
                    self.assertFalse(win.thinking_effort_combo.isEnabled())
                    self.assertTrue(win.temperature_check.isEnabled())
                    self.assertFalse(win.temperature_spin.isEnabled())
                    self.assertEqual(win.temperature_spin.maximum(), 1.0)

                    win.temperature_check.setChecked(True)
                    win.temperature_spin.setValue(0.45)
                    self.assertTrue(win.temperature_spin.isEnabled())
                    saved = Settings.load()
                    self.assertTrue(saved.temperature_enabled)
                    self.assertEqual(saved.temperature, 0.45)

                    win.thinking_check.setChecked(True)
                    high_idx = win.thinking_effort_combo.findData("high")
                    win.thinking_effort_combo.setCurrentIndex(high_idx)
                    self.assertTrue(win.thinking_effort_combo.isEnabled())
                    self.assertFalse(win.temperature_check.isChecked())
                    self.assertFalse(win.temperature_check.isEnabled())
                    self.assertFalse(win.temperature_spin.isEnabled())
                    saved2 = Settings.load()
                    self.assertTrue(saved2.thinking_enabled)
                    self.assertEqual(saved2.thinking_effort, "high")
                    self.assertFalse(saved2.temperature_enabled)

                    win.thinking_check.setChecked(False)
                    self.assertTrue(win.temperature_check.isEnabled())
                    gemini_idx = win.provider_combo.findData("gemini")
                    win.provider_combo.setCurrentIndex(gemini_idx)
                    self.assertEqual(win.temperature_spin.maximum(), 2.0)

                    # Gemini 3.8 Flash allows temperature when thinking is off; Gemini 4 Hydrogen disables it
                    win.model_combo.setCurrentText("gemini-3.8-flash")
                    self.assertTrue(win.temperature_check.isEnabled())
                    win.model_combo.setCurrentText("gemini-4-hydrogen")
                    self.assertFalse(win.temperature_check.isEnabled())
                    self.assertFalse(win.temperature_spin.isEnabled())

                    self.assertTrue(win.split_spread_check.isChecked())
                    win.split_spread_check.setChecked(False)
                    self.assertFalse(Settings.load().split_two_page_spread)

                    # Switching to llama.cpp reveals server URL field and persists endpoint
                    self.assertTrue(win.server_url_container.isHidden())
                    llama_idx = win.provider_combo.findData("llamacpp")
                    with patch.object(ShiokazeWindow, "_fetch_llamacpp_models_async"):
                        win.provider_combo.setCurrentIndex(llama_idx)
                    self.assertFalse(win.server_url_container.isHidden())
                    win.server_url_input.setText("https://conv.shore-keeper.com/")
                    win.model_combo.setCurrentText("gemma4-local")
                    win._save_settings_from_ui()
                    saved_llama = Settings.load()
                    self.assertEqual(saved_llama.provider, "llamacpp")
                    self.assertEqual(saved_llama.llamacpp_base_url, "https://conv.shore-keeper.com/")
                    self.assertEqual(saved_llama.llamacpp_model, "gemma4-local")
                finally:
                    win.close()

    def test_window_ui_polish_and_accessibility(self) -> None:
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    self.assertIn("QPushButton:focus", win.styleSheet())
                    self.assertIn("QCheckBox:focus", win.styleSheet())
                    self.assertFalse(win.full_screen_btn.isEnabled())
                    self.assertFalse(win.reset_history_btn.isEnabled())
                    self.assertEqual(win.reset_history_btn.text(), "Reset History")

                    win._on_region_picked([10, 10, 400, 400])
                    self.assertTrue(win.full_screen_btn.isEnabled())
                    win._on_region_picked(None)
                    self.assertFalse(win.full_screen_btn.isEnabled())

                    self.assertTrue(
                        bool(win.status_label.textInteractionFlags() & Qt.TextSelectableByMouse)
                    )
                    win._set_status("Error: sample failure")
                    self.assertEqual(win.status_label.toolTip(), "Error: sample failure")
                    self.assertEqual(win.temperature_spin.textFromValue(0.20), "0.20")

                    win._set_busy_ui(True)
                    self.assertFalse(win.snapshot_btn.isEnabled())
                    self.assertEqual(win.snapshot_btn.text(), "Translating...")
                    win._set_busy_ui(False)
                    self.assertTrue(win.snapshot_btn.isEnabled())

                    llama_idx = win.provider_combo.findData("llamacpp")
                    with patch.object(ShiokazeWindow, "_fetch_llamacpp_models_async"):
                        win.provider_combo.setCurrentIndex(llama_idx)
                    win._fetch_user_initiated = True
                    win._fetch_target_url = "https://conv.shore-keeper.com"
                    win.fetch_models_btn.setEnabled(False)
                    win._on_llamacpp_models_ready([])
                    self.assertTrue(win.fetch_models_btn.isEnabled())
                    self.assertIn("Error: Could not fetch models", win.status_label.text())
                finally:
                    win.close()

    def test_overlay_hides_only_hovered_bubble(self) -> None:
        _app = QApplication.instance() or QApplication([])
        screen = _app.primaryScreen()
        geo = screen.geometry()
        overlay = BubbleOverlay(screen, hide_on_hover=True)
        try:
            items = [
                BubbleOverlayItem(
                    x=geo.x() + 100,
                    y=geo.y() + 100,
                    w=120,
                    h=80,
                    bg_rgb=(255, 255, 255),
                    fg_rgb=(0, 0, 0),
                    text="First",
                ),
                BubbleOverlayItem(
                    x=geo.x() + 400,
                    y=geo.y() + 100,
                    w=120,
                    h=80,
                    bg_rgb=(255, 255, 255),
                    fg_rgb=(0, 0, 0),
                    text="Second",
                ),
            ]
            overlay.set_items(items)

            # Cursor inside first bubble hides only index 0
            overlay._update_hover_for_global_pos(QPoint(geo.x() + 150, geo.y() + 140))
            self.assertEqual(overlay._hovered_indices, {0})

            # Disabling hide_on_hover restores all bubbles immediately
            overlay.set_hide_on_hover(False)
            self.assertEqual(overlay._hovered_indices, set())

            # Re-enabling and moving cursor outside keeps all bubbles visible
            overlay.set_hide_on_hover(True)
            overlay._update_hover_for_global_pos(QPoint(geo.x() + 150, geo.y() + 140))
            self.assertEqual(overlay._hovered_indices, {0})
            overlay._update_hover_for_global_pos(QPoint(geo.x() + 20, geo.y() + 20))
            self.assertEqual(overlay._hovered_indices, set())
        finally:
            overlay.close()

    def test_overlay_stays_visible_when_app_unfocused(self) -> None:
        if not IS_MAC:
            self.skipTest("macOS-specific NSWindow/NSPanel behavior")
        _app = QApplication.instance() or QApplication([])
        overlay = BubbleOverlay(_app.primaryScreen())
        try:
            overlay.show()
            ns_win = _ns_window(overlay)
            self.assertIsNotNone(ns_win)
            self.assertFalse(bool(ns_win.hidesOnDeactivate()))
            self.assertFalse(bool(ns_win.canHide()))
            self.assertFalse(bool(ns_win.hasShadow()))

            overlay.set_items([BubbleOverlayItem(10, 10, 80, 40, (255, 255, 255), (0, 0, 0), "Hi")])
            self.assertTrue(overlay.isVisible())
            overlay.clear_items()
            self.assertFalse(overlay.isVisible())
        finally:
            overlay.close()

    def test_overlay_layout_cache_reuses_and_prunes(self) -> None:
        _app = QApplication.instance() or QApplication([])
        overlay = BubbleOverlay(_app.primaryScreen())
        try:
            overlay.resize(320, 240)
            b1 = BubbleOverlayItem(10, 10, 120, 60, (255, 255, 255), (0, 0, 0), "First line")
            b2 = BubbleOverlayItem(150, 10, 120, 60, (255, 255, 255), (0, 0, 0), "Second line")

            fit_calls = 0
            orig_fit = overlay._fit_font

            def counted_fit(*args, **kwargs):
                nonlocal fit_calls
                fit_calls += 1
                return orig_fit(*args, **kwargs)

            with patch.object(overlay, "_fit_font", side_effect=counted_fit):
                overlay.set_items([b1])
                overlay.grab()
                self.assertEqual(fit_calls, 1)

                # Streaming append keeps b1 cached and only computes b2
                overlay.set_items([b1, b2])
                overlay.grab()
                self.assertEqual(fit_calls, 2)

                # Repaint with identical items uses cache completely
                overlay.grab()
                self.assertEqual(fit_calls, 2)
                self.assertEqual(len(overlay._layout_cache), 2)

                # Removing b1 prunes its cache entry
                overlay.set_items([b2])
                overlay.grab()
                self.assertEqual(fit_calls, 2)
                self.assertEqual(len(overlay._layout_cache), 1)

                overlay.clear_items()
                self.assertEqual(len(overlay._layout_cache), 0)
        finally:
            overlay.close()


class TestPageCache(unittest.TestCase):
    def test_thumbnail_cache_hit_jitter_local_miss_and_lru(self) -> None:
        cache = PageCache(max_entries=2)
        scope = (None, "claude", "claude-sonnet-4-6", "", 0.3)
        origin = (0, 0)

        page1 = np.full((160, 240), 240, dtype=np.int16)
        page1[20:60, 30:80] = 20
        item1 = [BubbleOverlayItem(30, 20, 50, 40, (255, 255, 255), (0, 0, 0), "Page 1")]
        cache.put(page1, origin, scope, item1)

        # Tiny 2x2 cursor/anti-aliasing jitter still hits
        jitter = page1.copy()
        jitter[5:7, 5:7] = 0
        hit = cache.lookup(jitter, origin, scope)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].text, "Page 1")

        # Localized small-bubble edit must MISS despite low global diff
        edited = page1.copy()
        edited[120:136, 180:204] = 10
        self.assertIsNone(cache.lookup(edited, origin, scope))

        # Changing context scope must MISS
        other_scope = (None, "claude", "claude-sonnet-4-6", "Ren = male", 0.3)
        self.assertIsNone(cache.lookup(page1, origin, other_scope))

        # LRU eviction when inserting 2 more distinct pages
        page2 = np.full((160, 240), 100, dtype=np.int16)
        page3 = np.full((160, 240), 180, dtype=np.int16)
        cache.put(page2, origin, scope, [BubbleOverlayItem(0, 0, 10, 10, (0, 0, 0), (255, 255, 255), "Page 2")])
        cache.put(page3, origin, scope, [BubbleOverlayItem(0, 0, 10, 10, (0, 0, 0), (255, 255, 255), "Page 3")])
        self.assertIsNone(cache.lookup(page1, origin, scope))
        self.assertIsNotNone(cache.lookup(page2, origin, scope))
        self.assertIsNotNone(cache.lookup(page3, origin, scope))

    def test_window_capture_uses_page_cache_before_ocr(self) -> None:
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    img = Image.new("RGB", (600, 400), (245, 245, 245))
                    fake_bubble = DetectedBubble(0, 50, 50, 100, 80, 0.95, "おはよう", (255, 255, 255), (0, 0, 0))
                    emitted = []
                    win.bubbles_ready.connect(lambda items, msg: emitted.append((items, msg)))

                    with patch("shiokaze.app.capture_screen", return_value=(img, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", return_value=[fake_bubble]
                    ) as mock_ocr, patch(
                        "shiokaze.app.translate_bubbles", return_value=["Morning!"]
                    ) as mock_tr:
                        win._run_capture_and_translate()
                        _app.processEvents()
                        self.assertEqual(mock_ocr.call_count, 1)
                        self.assertEqual(mock_tr.call_count, 1)

                        # Second capture of the same page must bypass OCR and API completely
                        win._run_capture_and_translate()
                        _app.processEvents()
                        self.assertEqual(mock_ocr.call_count, 1)
                        self.assertEqual(mock_tr.call_count, 1)
                        self.assertEqual(len(emitted), 2)
                        self.assertEqual(emitted[1][0][0].text, "Morning!")
                        self.assertIn("cache hit", emitted[1][1])
                finally:
                    win.close()

    def test_live_tick_clears_overlay_immediately_on_page_change(self) -> None:
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    img1 = Image.new("RGB", (600, 400), (245, 245, 245))
                    img2 = img1.copy()
                    # ~5% pixel change (0.03 < diff <= 0.09) should still clear stale bubbles immediately
                    draw = ImageDraw.Draw(img2)
                    draw.rectangle([20, 20, 140, 120], fill=(20, 20, 20))

                    from shiokaze.macos_window import downsample_gray

                    win._live_active = True
                    win._last_gray = downsample_gray(img1)
                    win.overlay.set_items(
                        [BubbleOverlayItem(50, 50, 100, 80, (255, 255, 255), (0, 0, 0), "Old")]
                    )
                    self.assertTrue(win.overlay.isVisible())

                    with patch("shiokaze.app.capture_screen", return_value=(img2, (0, 0))):
                        win._on_live_tick()

                    self.assertEqual(win.overlay.items, [])
                    self.assertFalse(win.overlay.isVisible())
                    self.assertTrue(win._pending_settle)
                finally:
                    win.close()

    def test_two_page_spread_streams_page1_then_page2(self) -> None:
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    img = Image.new("RGB", (1200, 800), (245, 245, 245))
                    b_right = DetectedBubble(0, 800, 100, 120, 80, 0.95, "右ページ", (255, 255, 255), (0, 0, 0))
                    b_left = DetectedBubble(1, 200, 100, 120, 80, 0.95, "左ページ", (255, 255, 255), (0, 0, 0))

                    def fake_detect(_img, _origin, confidence=0.3, split_spread=True, on_page_ready=None):
                        if on_page_ready is not None:
                            on_page_ready(0, 2, [b_right])
                            on_page_ready(1, 2, [b_left])
                        return [b_right, b_left]

                    emitted = []
                    win.bubbles_ready.connect(lambda items, msg: emitted.append((items, msg)))

                    def fake_translate(jp_list, _settings):
                        return ["Right page!" if t == "右ページ" else "Left page!" for t in jp_list]

                    with patch("shiokaze.app.capture_screen", return_value=(img, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", side_effect=fake_detect
                    ), patch("shiokaze.app.translate_bubbles", side_effect=fake_translate) as mock_tr:
                        win._run_capture_and_translate()
                        _app.processEvents()

                    self.assertEqual(mock_tr.call_count, 2)
                    self.assertEqual(len(emitted), 2)
                    self.assertEqual([i.text for i in emitted[0][0]], ["Right page!"])
                    self.assertIn("Page 1/2 ready", emitted[0][1])
                    self.assertEqual([i.text for i in emitted[1][0]], ["Right page!", "Left page!"])
                    self.assertIn("2 pages", emitted[1][1])
                finally:
                    win.close()

    def test_window_streams_individual_bubbles_and_cancels_stale_run(self) -> None:
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    img = Image.new("RGB", (800, 600), (245, 245, 245))
                    b0 = DetectedBubble(0, 500, 100, 120, 80, 0.95, "おはよう", (255, 255, 255), (0, 0, 0))
                    b1 = DetectedBubble(1, 200, 100, 120, 80, 0.95, "行こう", (255, 255, 255), (0, 0, 0))

                    def fake_detect(_img, _origin, confidence=0.3, split_spread=True, on_page_ready=None):
                        if on_page_ready is not None:
                            on_page_ready(0, 1, [b0, b1])
                        return [b0, b1]

                    emitted = []
                    win.bubbles_ready.connect(lambda items, msg: emitted.append(([i.text for i in items], msg)))

                    def fake_stream_translate(_jp_list, _settings, on_bubble=None, should_cancel=None):
                        if on_bubble is not None:
                            on_bubble(0, "Morning!")
                            on_bubble(1, "Let's go!")
                        return ["Morning!", "Let's go!"]

                    import threading as _threading

                    with patch("shiokaze.app.capture_screen", return_value=(img, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", side_effect=fake_detect
                    ), patch("shiokaze.app.translate_bubbles", side_effect=fake_stream_translate):
                        t = _threading.Thread(target=win._run_capture_and_translate)
                        t.start()
                        t.join(timeout=5.0)
                        _app.processEvents()

                    self.assertEqual(len(emitted), 3)
                    self.assertEqual(emitted[0][0], ["Morning!"])
                    self.assertIn("Translating 1/2", emitted[0][1])
                    self.assertEqual(emitted[1][0], ["Morning!", "Let's go!"])
                    self.assertIn("Translating 2/2", emitted[1][1])
                    self.assertEqual(emitted[2][0], ["Morning!", "Let's go!"])
                    self.assertIn("Translated 2 bubbles", emitted[2][1])

                    # Simulate page turn bumping _active_run_id mid-stream -> no stale cache or overlay write
                    emitted.clear()
                    win.page_cache.clear()

                    def fake_cancelled_stream(_jp_list, _settings, on_bubble=None, should_cancel=None):
                        if on_bubble is not None:
                            on_bubble(0, "Stale!")
                        win._active_run_id += 1
                        self.assertTrue(should_cancel())
                        if on_bubble is not None:
                            on_bubble(1, "Ignored!")
                        return ["Stale!", ""]

                    run_id = win._active_run_id
                    with patch("shiokaze.app.capture_screen", return_value=(img, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", side_effect=fake_detect
                    ), patch("shiokaze.app.translate_bubbles", side_effect=fake_cancelled_stream):
                        t2 = _threading.Thread(target=win._run_capture_and_translate, args=(run_id,))
                        t2.start()
                        t2.join(timeout=5.0)
                        _app.processEvents()

                    # Stale-overlay clear + first bubble before run_id bump were emitted;
                    # post-bump bubble and PageCache were skipped.
                    self.assertEqual(
                        emitted,
                        [
                            ([], "Detecting pages & speech bubbles..."),
                            (["Stale!"], "Translating 1/2 bubbles..."),
                        ],
                    )
                    self.assertEqual(len(win.page_cache._entries), 0)
                finally:
                    win.close()

    def test_dialogue_history_updates_and_isolates_page_cache_hit(self) -> None:
        import threading as _threading

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            settings_file = app_dir / "settings.json"
            with patch.object(config_mod, "APP_SUPPORT_DIR", app_dir), patch.object(
                config_mod, "SETTINGS_PATH", settings_file
            ), patch.object(ShiokazeWindow, "_warmup_pipeline"), patch(
                "shiokaze.app.GlobalHotkeys.start"
            ), patch("shiokaze.app.QSystemTrayIcon.show"):
                win = ShiokazeWindow()
                try:
                    img1 = Image.new("RGB", (600, 800), (245, 245, 245))
                    img2 = Image.new("RGB", (600, 800), (200, 200, 200))
                    page1_bubbles = [
                        DetectedBubble(0, 100, 100, 120, 80, 0.9, "大丈夫？", (255, 255, 255), (0, 0, 0))
                    ]
                    page2_bubbles = [
                        DetectedBubble(1, 100, 100, 120, 80, 0.9, "うん", (255, 255, 255), (0, 0, 0))
                    ]
                    seen_histories: list[list[tuple[str, str]]] = []

                    def fake_translate(jp_texts, settings, on_bubble=None, should_cancel=None, history=None):
                        seen_histories.append(list(history or []))
                        return ["Are you okay?"] if jp_texts == ["大丈夫？"] else ["Yeah."]

                    # Capture 1: Page 1 miss -> updates _dialogue_history
                    with patch("shiokaze.app.capture_screen", return_value=(img1, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", return_value=page1_bubbles
                    ), patch("shiokaze.app.translate_bubbles", side_effect=fake_translate):
                        t1 = _threading.Thread(target=win._run_capture_and_translate, args=(win._active_run_id,))
                        t1.start()
                        t1.join(timeout=5.0)
                        _app.processEvents()

                    self.assertEqual(list(win._dialogue_history), [("大丈夫？", "Are you okay?")])
                    self.assertEqual(seen_histories, [[]])

                    # Capture 2: Page 1 cache hit -> translate not called, history NOT duplicated
                    with patch("shiokaze.app.capture_screen", return_value=(img1, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", side_effect=AssertionError("PageCache should skip OCR")
                    ), patch("shiokaze.app.translate_bubbles", side_effect=AssertionError("PageCache should skip LLM")):
                        win._run_capture_and_translate(win._active_run_id)
                        _app.processEvents()

                    self.assertEqual(list(win._dialogue_history), [("大丈夫？", "Are you okay?")])

                    # Capture 3: Page 2 miss -> receives Page 1 history cleanly
                    with patch("shiokaze.app.capture_screen", return_value=(img2, (0, 0))), patch.object(
                        win.pipeline, "detect_and_ocr", return_value=page2_bubbles
                    ), patch("shiokaze.app.translate_bubbles", side_effect=fake_translate):
                        t3 = _threading.Thread(target=win._run_capture_and_translate, args=(win._active_run_id,))
                        t3.start()
                        t3.join(timeout=5.0)
                        _app.processEvents()

                    self.assertEqual(seen_histories[-1], [("大丈夫？", "Are you okay?")])
                    self.assertEqual(
                        list(win._dialogue_history),
                        [("大丈夫？", "Are you okay?"), ("うん", "Yeah.")],
                    )

                    # Reset History button & method clear history cleanly
                    self.assertEqual(win.reset_history_btn.text(), "Reset History (2)")
                    self.assertTrue(win.reset_history_btn.isEnabled())
                    win.reset_dialogue_history()
                    self.assertEqual(list(win._dialogue_history), [])
                    self.assertEqual(win.reset_history_btn.text(), "Reset History")
                    self.assertFalse(win.reset_history_btn.isEnabled())

                    # Context change clears history automatically
                    win._dialogue_history.append(("A", "B"))
                    win.context_input.setPlainText("Hero = male")
                    win._save_settings_from_ui()
                    self.assertEqual(list(win._dialogue_history), [])
                finally:
                    win.close()


class TestPipelineHelpers(unittest.TestCase):
    def test_detect_panels_and_spread_split(self) -> None:
        img = Image.new("RGB", (1200, 800), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        # Right page: two stacked panels; Left page: one large panel; clean center gutter at x=600
        draw.rectangle([640, 40, 1150, 380], outline=(15, 15, 15), width=4)
        draw.rectangle([640, 410, 1150, 760], outline=(15, 15, 15), width=4)
        draw.rectangle([50, 40, 560, 760], outline=(15, 15, 15), width=4)
        img_np = np.asarray(img)

        boxes = [(850, 80, 950, 180), (850, 460, 950, 560), (200, 120, 320, 240)]
        split_x = detect_spread_split(img_np, boxes)
        self.assertIsNotNone(split_x)
        self.assertTrue(560 <= split_x <= 640, split_x)

        # Single portrait image must not split
        portrait = np.full((900, 600, 3), 255, dtype=np.uint8)
        self.assertIsNone(detect_spread_split(portrait, [(100, 100, 200, 200), (350, 200, 450, 300), (200, 500, 300, 600)]))

        right_panels = detect_panels(img_np, x_bounds=(split_x, 1200))
        self.assertGreaterEqual(len(right_panels), 2)
        self.assertLess(right_panels[0][1], right_panels[1][1])

        # Panel-aware sorting keeps panel 1 bubbles before panel 2 even if panel 2 bubble is higher
        b_p1 = DetectedBubble(0, 850, 260, 80, 60, 0.9, "一", (255, 255, 255), (0, 0, 0))
        b_p2 = DetectedBubble(1, 200, 90, 80, 60, 0.9, "二", (255, 255, 255), (0, 0, 0))
        ordered = sort_bubbles_with_panels([b_p2, b_p1], [(640, 40, 1150, 760), (50, 40, 560, 760)])
        self.assertEqual([b.jp_text for b in ordered], ["一", "二"])

    def test_xy_cut_panel_order_and_best_overlap_assignment(self) -> None:
        # Multi-column manga layout:
        # Top wide panel, then 3 columns below (Right stacked 2 panels, Center tall, Left tall)
        top = (1260, 0, 2338, 840)
        r_mid = (1892, 857, 2235, 1179)
        r_bot = (1886, 1199, 2337, 1671)
        c_tall = (1482, 871, 1882, 1672)
        l_tall = (1257, 856, 1476, 1564)

        ordered_panels = sort_panels_xy_rtl([l_tall, r_bot, c_tall, r_mid, top])
        self.assertEqual(ordered_panels, [top, r_mid, r_bot, c_tall, l_tall])

        # Edge-overlapping panels: bubble belongs 100% to p_left even though its center clips p_wide by 2px
        p_wide = (345, 0, 1085, 1209)
        p_left = (103, 619, 449, 1238)
        b_wide = DetectedBubble(0, 900, 100, 100, 100, 0.9, "一", (255, 255, 255), (0, 0, 0))
        b_edge = DetectedBubble(1, 288, 625, 118, 233, 0.9, "二", (255, 255, 255), (0, 0, 0))
        b_left2 = DetectedBubble(2, 120, 900, 100, 100, 0.9, "三", (255, 255, 255), (0, 0, 0))
        sorted_b = sort_bubbles_with_panels([b_edge, b_left2, b_wide], [p_wide, p_left])
        self.assertEqual([b.jp_text for b in sorted_b], ["一", "二", "三"])
    def test_color_sampling(self) -> None:
        white_bubble = np.full((100, 100, 3), 255, dtype=np.uint8)
        white_bubble[40:60, 40:60] = 0
        bg, fg = _sample_bubble_colors(white_bubble)
        self.assertEqual(bg, (255, 255, 255))
        self.assertEqual(fg, (20, 20, 20))

        dark_bubble = np.full((100, 100, 3), 15, dtype=np.uint8)
        dark_bubble[40:60, 40:60] = 250
        bg2, fg2 = _sample_bubble_colors(dark_bubble)
        self.assertEqual(bg2, (15, 15, 15))
        self.assertEqual(fg2, (245, 245, 245))

    def test_manga_rtl_sorting(self) -> None:
        b_left = DetectedBubble(0, 50, 40, 80, 100, 0.9, "左", (255, 255, 255), (0, 0, 0))
        b_right = DetectedBubble(1, 300, 45, 80, 100, 0.9, "右", (255, 255, 255), (0, 0, 0))
        b_bottom = DetectedBubble(2, 200, 260, 80, 100, 0.9, "下", (255, 255, 255), (0, 0, 0))
        ordered = _sort_manga_rtl([b_left, b_bottom, b_right])
        self.assertEqual([b.jp_text for b in ordered], ["右", "左", "下"])

        # Wide panel with side-by-side dialogue pairs (like 2page3/2page4): read right pair top-to-bottom first
        r_top = DetectedBubble(0, 925, 662, 91, 136, 0.9, "R1", (255, 255, 255), (0, 0, 0))
        r_bot = DetectedBubble(1, 827, 752, 90, 140, 0.9, "R2", (255, 255, 255), (0, 0, 0))
        c_top = DetectedBubble(2, 479, 663, 100, 144, 0.9, "C1", (255, 255, 255), (0, 0, 0))
        c_bot = DetectedBubble(3, 390, 780, 115, 132, 0.9, "C2", (255, 255, 255), (0, 0, 0))
        l_top = DetectedBubble(4, 235, 668, 138, 231, 0.9, "L1", (255, 255, 255), (0, 0, 0))
        l_bot = DetectedBubble(5, 126, 689, 127, 218, 0.9, "L2", (255, 255, 255), (0, 0, 0))
        wide_ordered = _sort_manga_rtl([l_bot, c_top, r_bot, l_top, c_bot, r_top])
        self.assertEqual([b.jp_text for b in wide_ordered], ["R1", "R2", "C1", "C2", "L1", "L2"])

    def test_hyphenate_long_words(self) -> None:
        _app = QApplication.instance() or QApplication([])
        font = QFont("Arial")
        font.setPixelSize(14)
        fm = QFontMetricsF(font)
        wrapped = _hyphenate_long_words(fm, "Unbelievable!", 42.0)
        self.assertIn("-\n", wrapped)
        self.assertNotIn(" \n", wrapped)

    def test_detector_and_manga_ocr_end_to_end(self) -> None:
        # Draw a panel containing a white bubble AND floating Japanese text outside the bubble
        img = Image.new("RGB", (700, 600), (225, 225, 230))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 680, 580], outline=(30, 30, 30), width=4)
        draw.ellipse([320, 70, 620, 350], fill=(255, 255, 255), outline=(10, 10, 10), width=5)

        font_candidates = [
            "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        jp_font = None
        for fp in font_candidates:
            if os.path.exists(fp):
                jp_font = ImageFont.truetype(fp, 34)
                break
        if jp_font is None:
            self.skipTest("No Japanese system font found for synthetic bubble rendering.")

        draw.text((400, 165), "大丈夫\nですか", fill=(10, 10, 10), font=jp_font)
        draw.text((80, 380), "えっ！？", fill=(15, 15, 15), font=jp_font)

        pipe = BubblePipeline()
        bubbles = pipe.detect_and_ocr(img, origin=(100, 50), confidence=0.25)
        self.assertGreaterEqual(len(bubbles), 1)
        self.assertTrue(any("大丈夫" in b.jp_text or "です" in b.jp_text for b in bubbles), bubbles)
        self.assertGreater(bubbles[0].x, 100)
        self.assertGreater(bubbles[0].y, 50)
        self.assertEqual(bubbles[0].fg_rgb, (20, 20, 20))

    def test_panel_detector_uses_only_frame_class(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(config_mod, "DEFAULT_MODELS_DIR", Path(tmpdir)):
                self.assertEqual(
                    config_mod.resolve_detector_model_id(),
                    "ogkalu/comic-text-and-bubble-detector",
                )
                self.assertEqual(
                    config_mod.resolve_panel_detector_model_id(),
                    "mayocream/comic-layout-yolo26s",
                )

        class FakeBoxes:
            def __init__(self, xyxy, cls_ids, confs) -> None:
                self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
                self.cls = torch.tensor(cls_ids, dtype=torch.float32)
                self.conf = torch.tensor(confs, dtype=torch.float32)

        class FakeResult:
            names = {0: "frame", 1: "text", 2: "balloon"}
            boxes = FakeBoxes(
                xyxy=[
                    [10.0, 10.0, 590.0, 790.0],    # frame
                    [100.0, 100.0, 220.0, 260.0],  # balloon (ignored by panel detector)
                    [125.0, 125.0, 195.0, 235.0],  # text (ignored by panel detector)
                ],
                cls_ids=[0.0, 2.0, 1.0],
                confs=[0.95, 0.91, 0.88],
            )

        class FakeYolo:
            def predict(self, *args, **kwargs):
                return [FakeResult()]

        pipe = BubblePipeline()
        pipe._panel_detector = FakeYolo()
        panels = pipe._detect_panel_boxes(Image.new("RGB", (600, 950), (255, 255, 255)))
        self.assertEqual(panels, [(10, 10, 590, 790)])

    def test_batched_ocr_area_sorted_and_order_restored(self) -> None:
        import torch

        pipe = BubblePipeline()
        pipe._processor = object()
        pipe._detector = object()

        seen_batch_sizes: list[int] = []
        seen_crop_widths: list[int] = []

        class FakePixelBatch:
            def __init__(self, widths: list[int]) -> None:
                self.pixel_values = torch.tensor([[float(w)] for w in widths], dtype=torch.float32)

        class FakeProcessor:
            def __call__(self, batch_crops, return_tensors="pt"):
                widths = [c.width for c in batch_crops]
                seen_batch_sizes.append(len(batch_crops))
                seen_crop_widths.extend(widths)
                return FakePixelBatch(widths)

        class FakeModel:
            device = torch.device("cpu")
            dtype = torch.float32

            def generate(self, pixel_values, max_length=300):
                self.last_max_length = max_length
                return pixel_values.to(torch.int64)

        class FakeTokenizer:
            def batch_decode(self, ids, skip_special_tokens=True):
                # Emit Japanese text tagged with crop width (except width==108 -> non-JP noise)
                out = []
                for row in ids.tolist():
                    w = row[0]
                    out.append("123" if w == 108 else f"あ{w}")
                return out

        class FakeOcr:
            processor = FakeProcessor()
            model = FakeModel()
            tokenizer = FakeTokenizer()

        pipe._ocr = FakeOcr()

        # 18 candidates spanning areas 400..10000 (width 100..200) -> splits into batches [16, 2]
        img = Image.new("RGB", (600, 600), (255, 255, 255))
        img_np = np.asarray(img)
        candidates = []
        for idx in range(18):
            # Reverse order sizes so sorting by area actually reorders them
            size = 200 - idx * 5  # 200, 195, ..., 115 (100+8 padding => widths 208..123; idx=17 -> 115)
            box = (10, 10, 10 + size, 10 + size)
            candidates.append((0.9, "text_bubble", box))
        # Replace one candidate with box width 100 (+8px pad = 108) to verify non-JP filtering
        candidates[0] = (0.9, "text_bubble", (10, 10, 110, 110))

        bubbles = pipe.ocr_candidates(
            img,
            img_np,
            origin=(0, 0),
            bubble_containers=[],
            candidates=candidates,
        )

        self.assertEqual(seen_batch_sizes, [16, 2])
        self.assertEqual(seen_crop_widths, sorted(seen_crop_widths))
        self.assertEqual(pipe._ocr.model.last_max_length, 300)
        # Candidate 0 (width 100 -> crop width 108) was filtered as non-JP, leaving 17 bubbles
        self.assertEqual(len(bubbles), 17)
        self.assertTrue(all(b.jp_text.startswith("あ") for b in bubbles))
        self.assertNotIn("あ108", [b.jp_text for b in bubbles])


if __name__ == "__main__":
    unittest.main()
