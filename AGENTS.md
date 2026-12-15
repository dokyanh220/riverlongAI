---
description: Quy tắc làm việc bắt buộc cho AI Agent trong dự án River Long (Pure-Rust Vietnamese LLM)
---

# AGENTS.md — Quy tắc Dự án `River Long`

File này tự động được Antigravity (và các AI coding agent hỗ trợ `AGENTS.md`) nạp khi làm việc trong repo này. Bạn có thể tự do thêm, sửa hoặc xóa bất kỳ quy tắc nào bên dưới.

---

## 1. Bất biến Kỹ thuật (Hard Constraints)
- **100% Rust cho lõi ML:** Toàn bộ tokenizer runtime, data prep (`src/data.rs`), kiến trúc model (`src/model.rs`), forward/backward, optimizer (`src/optim.rs`), training loop (`src/train.rs`), eval (`src/eval.rs`), và inference (`src/infer.rs`) phải viết bằng **Rust + Burn `0.22.1`** (`burn-flex` CPU / `burn-cuda` GPU).
- **Không dùng pretrained weights:** Mọi mô hình phải huấn luyện từ khởi tạo ngẫu nhiên (Training from Scratch).
- **Tách biệt Python:** Không dùng Python hay PyTorch trong bất kỳ bước forward, backward, optimizer hay training loop nào. Python chỉ được đặt trong `scripts/` làm công cụ tải dữ liệu/phân tích phụ trợ độc lập.

## 2. Kỷ luật Code (`/ponytail` — Tối giản & Thực dụng)
- **YAGNI:** Giữ cấu trúc **1 Cargo crate (`riverlong`)** gọn nhẹ; không tạo trait/abstraction, config flag hay dependency mới khi chưa có nhu cầu thực tế.
- **Sổ nợ kỹ thuật:** Mọi ý tưởng tối ưu để dành cho Phase 2 (`GQA`, `QK-Norm`, `NorMuon`, `ElastoCanon`, `Dig-Woodbury`...) chỉ ghi chú bằng comment `// ponytail: ...`, không cài sớm.
- **Kiểm chứng trước khi báo xong:** Sau mọi thay đổi trong `src/` hoặc `Cargo.toml`, bắt buộc chạy `cargo test --offline` (và trên Windows nhớ nạp MSVC `vcvars64.bat` khi cần `link.exe`).
- **Không hardcode siêu tham số:** Mọi cấu hình model và training đọc từ `configs/*.toml`.

## 3. Nguyên tắc Dữ liệu & Đánh giá Trung thực
- **Ưu tiên 100% nguồn người viết thật:** Không chủ động thu thập dữ liệu AI-generated và không tự sinh hàng loạt Q&A để lấp dung lượng.
- **Chống rò rỉ dữ liệu:** Giữ nguyên cơ chế hash-first SHA-256 split trước dedup (`train_eval_overlap == 0`) và chuẩn hóa Unicode NFC.
- **Trung thực số liệu:** Không đánh đồng `val_loss` thấp với khả năng hiểu ngôn ngữ; luôn đối chiếu thêm `BPB`, `utf8_replacement_rate`, `repeated_trigram_fraction` và đọc mẫu sinh tiếng Việt thật.

## 4. Tổ chức Thư mục & Giao tiếp
- **Tài liệu (`docs/`):** Giữ đúng 5 thư mục chức năng (`overview/`, `architecture/`, `data/`, `training/`, `evaluation/`) và cập nhật `docs/README.md` khi thêm tài liệu mới.
- **Cloud Notebooks (`notebooks/`):** Dùng `!` hoặc `subprocess` thay vì `%%bash` cho các lệnh chạy lâu trên Kaggle để log in trực tiếp.
- **Ngôn ngữ phản hồi:** Trả lời ngắn gọn, súc tích bằng tiếng Việt, giữ thuật ngữ kỹ thuật tiếng Anh chuẩn.

---

## 5. Quy tắc Riêng của Bạn (Tự thêm tại đây)
- Không tự `git commit` hoặc `git push` khi tôi chưa yêu cầu.
- Luôn giải thích ngắn gọn trước khi sửa từ 3 file trở lên.
- Luôn giải thích và command cho những tên biến, cập nhật tài liệu giải thích tên thông số kỹ thuật.
- Luôn giải thích tên hàm và command chức năng của hàm.
- Luôn viết lệnh in log theo dõi hoạt động cho các cell của file .ipynb
- Luôn kiểm tra những thứ đã có và chưa có để bỏ qua hoặc chạy lệnh với file .ipynb
