"""Unit and local MPS pipeline tests for Shiokaze."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shiokaze.config import Settings
from shiokaze.pipeline import (
    BubblePipeline,
    DetectedBubble,
    _sample_bubble_colors,
    _sort_manga_rtl,
)
from shiokaze.translator import TranslationCache, _parse_json_translations, translate_bubbles


class TestTranslator(unittest.TestCase):
    def test_parse_json_variants(self) -> None:
        raw = '```json\n{"translations": [{"id": 0, "en": "Hey!"}, {"id": 1, "en": "Run!"}]}\n```'
        self.assertEqual(_parse_json_translations(raw, 2), ["Hey!", "Run!"])

        noisy = 'Here you go:\n{"translations": [{"id": 1, "en": "Second"}, {"id": 0, "en": "First"}]}\nDone.'
        self.assertEqual(_parse_json_translations(noisy, 2), ["First", "Second"])

    def test_claude_payload_omits_deprecated_temperature(self) -> None:
        captured_payloads = []

        class FakeResp:
            status_code = 200
            text = ""

            def json(self):
                return {"content": [{"type": "text", "text": '{"translations":[{"id":0,"en":"Hello!"}]}'}]}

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

    def test_cache_lru(self) -> None:
        cache = TranslationCache(max_entries=2)
        cache.put(("a",), ["1"])
        cache.put(("b",), ["2"])
        self.assertEqual(cache.get(("a",)), ["1"])
        cache.put(("c",), ["3"])
        self.assertIsNone(cache.get(("b",)))
        self.assertEqual(cache.get(("a",)), ["1"])


class TestPipelineHelpers(unittest.TestCase):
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

    def test_yolo_and_manga_ocr_end_to_end(self) -> None:
        # Draw a realistic manga panel with a white speech bubble containing Japanese text
        img = Image.new("RGB", (600, 600), (210, 210, 215))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 580, 580], outline=(30, 30, 30), width=4)
        draw.ellipse([160, 110, 440, 390], fill=(255, 255, 255), outline=(10, 10, 10), width=5)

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

        draw.text((240, 200), "大丈夫\nですか", fill=(10, 10, 10), font=jp_font)

        pipe = BubblePipeline()
        bubbles = pipe.detect_and_ocr(img, origin=(100, 50), confidence=0.25)
        self.assertGreaterEqual(len(bubbles), 1)
        self.assertTrue(any("大丈夫" in b.jp_text or "です" in b.jp_text for b in bubbles), bubbles)
        self.assertGreater(bubbles[0].x, 100)
        self.assertGreater(bubbles[0].y, 50)
        self.assertEqual(bubbles[0].fg_rgb, (20, 20, 20))
        # Verify polygon coordinates lie inside the bubble's own bounding box (not shifted)
        if bubbles[0].polygon:
            xs = [px for px, _ in bubbles[0].polygon]
            ys = [py for _, py in bubbles[0].polygon]
            self.assertGreaterEqual(min(xs), bubbles[0].x - 2)
            self.assertLessEqual(max(xs), bubbles[0].x + bubbles[0].w + 2)
            self.assertGreaterEqual(min(ys), bubbles[0].y - 2)
            self.assertLessEqual(max(ys), bubbles[0].y + bubbles[0].h + 2)


if __name__ == "__main__":
    unittest.main()
