# Kế hoạch phát triển Shiokaze v0.5.0

Tài liệu này tổng hợp lộ trình nâng cấp từ **v0.4.2** lên **v0.5.0**, tập trung vào 3 trụ cột: **(1) Bổ sung lịch sử hội thoại trượt cho ngữ cảnh dịch**, **(2) Tối ưu hiệu năng UI & phân tách vai trò detector**, và **(3) Dọn nợ kỹ thuật trong `app.py`**.

---

## 1. Ngữ cảnh dịch liên trang (`translator.py`, `app.py`)

### 1.1. Rolling Dialogue History (Lịch sử hội thoại trượt)
- **Mục tiêu:** Giúp LLM (cả cloud lẫn `llama.cpp` 12B) giữ đúng đại từ, xưng hô và mạch hội thoại giữa các trang liên tiếp mà vẫn giữ nguyên cấu trúc payload JSON phẳng `{"0": "...", "1": "..."}`.
- **Thiết kế:**
  - Duy trì bộ đệm trượt `8–12` cặp `[JP] -> [EN]` gần nhất theo phiên đọc hiện tại (`_dialogue_history: deque[tuple[str, str]]`).
  - Đưa vào prompt dưới dạng mục tham khảo chỉ đọc (*Previous dialogue for context only — do NOT translate or include in output*).
  - **Nối mạch spread 2 trang:** Khi bật `Split 2-page`, đính kèm các câu JP cuối của Trang 1 (Phải) vào ngữ cảnh của Trang 2 (Trái) để giữ mạch chuyển trang liền lạc.
  - **Kiểm soát Cache & Reset:**
    - Không đẩy lại các trang đọc từ `PageCache` hit vào đuôi lịch sử mới nhất để tránh xáo trộn dòng thời gian.
    - Thêm nút **Reset History** trên UI và tự động xóa lịch sử khi thay đổi `translation_context` hoặc đổi vùng chụp (`region`).

---

## 2. Tối ưu hiệu năng UI & Pipeline (`overlay.py`, `pipeline.py`, `translator.py`)

### 2.1. Cache layout font trên `BubbleOverlay` (loại bỏ $O(N^2)$ khi streaming)
- **Vấn đề hiện tại:** Mỗi lần stream thêm 1 bong bóng mới, `BubbleOverlay.paintEvent` tính lại `_inscribed_box` và `_fit_font` cho toàn bộ các bong bóng đã hiện trước đó.
- **Giải pháp:**
  - Cache kết quả `(text_box, fitted_font, flags, fitted_text)` theo khóa `(item_coords, item.text, font_family, min_font_size, max_font_size)` và chỉ tính mới cho các item chưa có trong cache.
  - Giữ hiệu năng vẽ mượt trên trang dày đặc `30+` bong bóng khi streaming liên tục.

### 2.2. Phân tách vai trò Detector (giữ RT-DETR cho text/bubble, dùng YOLO26s riêng cho panel)
- **Đánh giá & Quyết định:** Sau khi thử nghiệm thực tế hợp nhất toàn bộ sang `mayocream/comic-layout-yolo26s`, phần phát hiện `text` và `balloon` của **`ogkalu/comic-text-and-bubble-detector` (RT-DETR-v2)** vẫn cho độ chính xác và recall tốt hơn.
- **Kiến trúc chốt cho v0.5.0:**
  - Giữ `ogkalu/comic-text-and-bubble-detector` làm detector chính cho **`text_bubble`**, **`text_free`** và khung chứa **`bubble`**.
  - Giới hạn `mayocream/comic-layout-yolo26s` chỉ đọc class **`frame`** để phát hiện khung **panel** (kèm OpenCV `detect_panels` làm fallback), không dùng output `text`/`balloon` của `YOLO26s` để thay thế RT-DETR-v2.

### 2.3. Độ bền mạng cho SSE Streaming
- Trong `_stream_json_translation`: nếu SSE stream bị ngắt kết nối hoặc trả JSON thiếu trước khi kết thúc (không phải do `should_cancel`), tự động fallback sang 1 lần gọi non-stream hoặc thông báo rõ trạng thái thay vì mất toàn bộ trang.

---

## 3. Tái cấu trúc & Bảo mật nhẹ (`app.py`, `config.py`, `README.md`)

- **Tách `src/shiokaze/app.py` (~1,344 dòng):**
  - Tách Qt stylesheet / UI builder khỏi lớp điều phối capture → OCR → stream translation (`TranslationCoordinator` / `styles.py`) để code gọn và dễ viết unit test hơn.
- **An toàn cấu hình & cập nhật tài liệu:**
  - Siết quyền file `settings.json` (`0o600` trên macOS) hoặc hỗ trợ tùy chọn lưu API key qua macOS Keychain.
  - Cập nhật [README.md](../README.md) phản ánh đúng bộ model mới nhất sau khi hợp nhất detector và hướng dẫn dùng `llama.cpp`.

---

## 4. Lộ trình thực hiện & Kiểm thử đề xuất

| Giai đoạn | Hạng mục | Tiêu chí đạt |
| --- | --- | --- |
| **Phase 1** | `BubbleOverlay` layout cache + SSE fallback | Unit test pass; giảm rõ số lần gọi `_fit_font` khi stream 30 bong bóng |
| **Phase 2** | Rolling Dialogue History + nút Reset | Unit test kiểm tra trượt lịch sử, cô lập `PageCache`, nối mạch 2 trang |
| **Phase 3** | Giữ RT-DETR text/bubble + YOLO26s riêng panel + tách `styles.py` + `0o600` settings | Chất lượng detect giữ nguyên chuẩn `ogkalu`, tách module UI gọn và toàn bộ unit test pass |
