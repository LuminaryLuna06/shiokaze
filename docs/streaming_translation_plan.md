# Kế hoạch Streaming Translation (Hiển thị từng bong bóng ngay khi dịch xong)

Tài liệu này mô tả thiết kế kỹ thuật để nâng cấp luồng dịch trong Shiokaze sang **HTTP SSE Streaming**, tận dụng schema JSON gọn (`{"0": "...", "1": "..."}`) nhằm vẽ từng bong bóng đã dịch lên overlay ngay lập tức thay vì chờ cả trang hoàn tất.

---

## 1. Tổng quan luồng dữ liệu

```mermaid
flowchart LR
    A["OCR xong 1 trang (page_bubbles)"] --> B["Gọi API Stream (Claude / Gemini SSE)"]
    B --> C["Lọc delta text (bỏ thinking/thought)"]
    C --> D["_IncrementalJsonMapParser.feed(chunk)"]
    D -->|"Hoàn thành cặp (id, en_text)"| E["Kiểm tra run_id == _active_run_id"]
    E --> F["Thêm BubbleOverlayItem + emit bubbles_ready"]
    F --> G["BubbleOverlay vẽ ngay bubble đó"]
    B -->|"Stream kết thúc đủ trang"| H["Lưu TranslationCache & PageCache"]
```

---

## 2. Chi tiết thay đổi theo từng module

### Bước 1: Bộ parser JSON tăng dần (`_IncrementalJsonMapParser`) trong `src/shiokaze/translator.py`
- Vì output đã chuyển sang object phẳng `{"0": "Morning!", "1": "Let's go!"}`, ta sử dụng một state machine đọc theo ký tự thay vì chờ toàn bộ JSON:
  - Theo dõi các trạng thái: `depth` (`{` / `}` ngoài chuỗi), `in_string`, `escape` (`\`), đọc cặp `key` ở `depth == 1` → chờ dấu `:` → đọc chuỗi `value` cho tới dấu `"` đóng hợp lệ.
  - Ngay khi kết thúc dấu `"` đóng của `value`, decode chuẩn bằng `json.loads(...)` (xử lý trọn vẹn `\n`, `\"`, `\uXXXX`) và phát ra `(int(key), en_text.strip())`.
  - **Lợi ích:** Mỗi bubble chỉ được render khi **đã đủ trọn vẹn cả câu dịch**, tránh nhấp nháy co giãn font chữ khi từng token đang stream dở.
- Giữ `_parse_json_translations` làm lớp fallback cuối stream nếu model trả về định dạng ngoài dự kiến.

### Bước 2: Hỗ trợ SSE Streaming cho Claude & Gemini trong `src/shiokaze/translator.py`
- Mở rộng `translate_bubbles(..., on_bubble: Callable[[int, str], None] | None = None)` (hoặc tách `translate_bubbles_stream`):
  - **Cache hit:** Nếu `_CACHE.get(cache_key)` đã có kết quả, gọi ngay `on_bubble(i, text)` và trả về luôn không mở kết nối mạng.
  - **Anthropic Claude (`_translate_claude`):**
    - Khi có `on_bubble`, bật `"stream": True` trong JSON body và dùng `client.stream("POST", "https://api.anthropic.com/v1/messages", ...)`.
    - Đọc từng dòng `resp.iter_lines()` theo chuẩn SSE (`data: {...}`): chỉ lấy `event["type"] == "content_block_delta"` có `delta["type"] == "text_delta"` (bỏ qua `thinking_delta`).
  - **Google Gemini (`_translate_gemini`):**
    - Khi có `on_bubble`, đổi endpoint sang `:streamGenerateContent?alt=sse` và dùng `client.stream("POST", url, ...)`.
    - Đọc từng dòng `data: {...}`: duyệt `candidates[0].content.parts`, lấy `p["text"]` với điều kiện `p.get("thought")` không phải `True`.
  - **Hoàn tất stream:** Gom toàn bộ text đã nhận, đảm bảo đủ `count` phần tử (fallback qua `_parse_json_translations` nếu thiếu), rồi mới lưu vào `_CACHE.put(cache_key, result)`.

### Bước 3: Cập nhật Overlay theo từng bong bóng trong `src/shiokaze/app.py` & `src/shiokaze/overlay.py`
- Trong `ShiokazeWindow._run_capture_and_translate`:
  - Duy trì danh sách `BubbleOverlayItem` đã dịch xong theo từng trang (được bảo vệ bởi `threading.Lock` khi spread 2 trang chạy song song Trang 1 và Trang 2).
  - Trong callback `on_bubble(idx, en_text)`:
    1. Kiểm tra `run_id == self._active_run_id` — nếu người dùng vừa lật trang (`_on_live_tick` đã tăng `_active_run_id`), dừng đọc stream/bỏ qua cập nhật để không vẽ đè overlay trang cũ lên trang mới.
    2. Tạo `BubbleOverlayItem` cho `page_bubbles[idx]` với `en_text`, rồi `bubbles_ready.emit(snapshot, status_text)` ngay lập tức.
  - **PageCache an toàn:** Chỉ gọi `self.page_cache.put(...)` sau khi **toàn bộ** trang/spread dịch xong hoàn chỉnh (tránh lưu bản dịch dở dang nếu bị hủy giữa chừng).
- Trong `BubbleOverlay.set_items`:
  - Giữ trạng thái `_hovered_indices` ổn định theo tọa độ con trỏ hiện tại khi danh sách item được bổ sung dần, tránh bubble đang di chuột qua bị nháy hiện lại.

---

## 3. Về việc chia 2 trang (2-Page Spread) khi đã có Streaming

**Vẫn cần giữ bước chia 2 trang** (`detect_spread_split` + `detect_panels` theo từng nửa trang) vì lý do **đọc đúng thứ tự và ngữ cảnh**:
1. **Thứ tự đọc & ngữ cảnh LLM (bắt buộc):** Nếu không tách ở rãnh giữa, `_sort_manga_rtl` sẽ quét ngang xuyên cả 2 trang — trộn các bong bóng trên cùng của Trang Trái xen vào giữa các bong bóng của Trang Phải. Streaming không sửa được lỗi thứ tự `id` đầu vào này.
2. **Chiến lược gọi API với spread 2 trang khi stream:**
   - **Giữ 2 stream song song theo từng trang (khuyên dùng mặc định):** Nhờ `on_page_ready`, Trang 1 (bên phải) bắt đầu gọi API và stream chữ lên màn hình ngay khi vừa OCR xong nửa đầu (~`0.6s`), chồng lấn được thời gian OCR Trang 2 (~`0.65s`).
   - *(Tùy chọn tối ưu chi phí/mạch văn về sau)*: Vẫn dùng `split_spread` để đánh số đúng thứ tự Trang 1 → Trang 2, nhưng gửi 1 stream request chung nếu muốn tiết kiệm 1 lần system prompt / Thinking call (đánh đổi việc bong bóng đầu tiên chờ thêm ~`0.65s` OCR của Trang 2).

---

## 4. Kế hoạch kiểm thử (`tests/test_core.py`)

1. **Unit test `_IncrementalJsonMapParser`:**
   - Cắt chunk ngẫu nhiên giữa key, giữa chuỗi escaped (`\"`, `\n`), và giữa các ký tự UTF-8; xác nhận chỉ emit ngay khi kết thúc từng value.
2. **Mock SSE Streaming cho Claude & Gemini:**
   - Giả lập `httpx.Client.stream` trả về `iter_lines()` gồm `thinking_delta` / `thought: true` xen lẫn `text_delta`; kiểm tra `on_bubble` nhận lần lượt từng bong bóng trước khi stream kết thúc.
3. **Test hủy giữa chừng (`run_id` mismatch) & `PageCache`:**
   - Xác nhận khi `_active_run_id` đổi giữa lúc stream, overlay không nhận thêm bubble cũ và `PageCache` không lưu dữ liệu thiếu.
4. **Chạy lại toàn bộ test suite (`.venv/bin/python -m unittest discover -s tests -v`).**
