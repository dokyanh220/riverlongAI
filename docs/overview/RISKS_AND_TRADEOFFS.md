# RISKS AND TRADEOFFS: Rủi ro Kỹ thuật, Đánh đổi & Giới hạn Khả thi

**Tài liệu số:** 10 · **Phạm vi:** Ma trận rủi ro toàn dự án (Rust ML, số học T4, dữ liệu tiếng Việt, vận hành cloud), bảng phân tích đánh đổi mọi quyết định kiến trúc, và danh sách trung thực những tính năng **không khả thi** ở ngân sách/phần cứng hiện tại.  
**Liên kết liên quan:** [TECHNICAL_ARCHITECTURE.md](../architecture/TECHNICAL_ARCHITECTURE.md) · [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md) · [CLOUD_INFRASTRUCTURE.md](../training/CLOUD_INFRASTRUCTURE.md)

---

## 1. Ma trận Rủi ro Kỹ thuật & Vận hành

| Nhóm | Rủi ro cụ thể | Mức độ | Xác suất | Dấu hiệu nhận biết sớm | Phương án giảm thiểu & Dự phòng |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Rust ML / Burn** | **CubeCL / `burn-cuda` lỗi kernel hoặc edge case trên Turing `sm_75`** (do Burn `0.22` vừa đại tu API lớn) | **Cao** | Trung bình | Lỗi biên dịch CUDA JIT, panic trong `RmsNorm`/`RotaryEncoding`, hoặc sai lệch kết quả giữa `Device::flex()` và `Device::cuda(0)`. | Bắt buộc chạy **M0 Smoke Test** trên T4 trước khi code model; khóa `Cargo.lock`; đối chiếu kết quả forward/backward giữa CPU `burn-flex` và GPU `burn-cuda` ở kích thước `1M`. *Dự phòng khẩn:* Nếu `burn-cuda` kẹt nặng trên `sm_75`, thử `burn-wgpu` (Vulkan trên T4) hoặc chuyển sang thuê GPU `sm_80+` / fallback sang `candle` ở lớp train tối giản. |
| **Rust ML / Burn** | **Thời gian compile Rust trên Kaggle 4 vCPU quá lâu** (6–12 phút/lần) | Trung bình | Cao | Đốt 15–20% quota mỗi phiên chỉ để chờ `cargo build`. | Pre-compile binary `riverlong` trên Linux Docker/VM có cùng CUDA toolkit rồi mount qua Kaggle Private Dataset (`riverlong-bin-cache`), hoặc cache `target/` sang `/tmp`. |
| **Số học / GPU** | **Train `f16` thuần trên T4 gây `NaN` / sụp gradient** (Burn `0.22` thiếu `GradScaler`, T4 không có `bf16`) | **Cao** | Cao | `grad_norm` thành `0.0` (underflow) hoặc `NaN` ngay trong 500 bước đầu khi thử `f16`. | **Không dùng `f16` cho v1 trên T4.** Dùng **FP32 thuần** (`5.81 GiB` ở `50M`, vừa thoải mái 16 GiB). Khi cần tốc độ `bf16`, thuê RTX 3090/4090 (`~\$0.21–\$0.47/h`) thay vì ép `f16` thiếu scaler trên T4. |
| **Số học / GPU** | **OOM VRAM** khi tăng batch hoặc context length | Trung bình | Trung bình | `CUDA_ERROR_OUT_OF_MEMORY` lúc khởi động step 1–2. | Tính bảo thủ trước theo công thức `MODEL_DESIGN.md` (giữ peak `< 12 GiB / 16 GiB`), ưu tiên giảm `micro_batch` và tăng `grad_accum` tương ứng. |
| **Dữ liệu VN** | **Văn bản rác, webnovel convert, spam cá cược hoặc vỡ mã Unicode** làm hỏng chất lượng sinh chữ | **Cao** | Cao | Mẫu sinh chữ toàn từ kiếm hiệp dịch máy, quảng cáo, hoặc ký tự `\u{FFFD}`. | Áp dụng bộ lọc tiếng Việt kế thừa từ `Meiiie-LLM` (`NFC`, tỷ lệ dấu $\ge 12\%$, regex chặn convert/nhà cái, `repeated_trigram <= 0.15`), kiểm tra mẫu trực tiếp trước khi đóng `.bin`. |
| **Dữ liệu VN** | **Data Leakage giữa Train và Validation** | **Cao** | Thấp–TB | `val_loss` thấp bất thường ngang `train_loss`, nhưng sinh văn bản kém trên prompt mới. | Hash-first split bằng `SHA-256` của văn bản NFC **trước khi** deduplicate & đóng shard; chạy kiểm chứng `train_eval_overlap == 0`. |
| **Dữ liệu VN** | **Loãng tri thức (`FineWeb-2` toàn tin tức)** như Cú vấp #2 của `Meiiie-LLM` | Trung bình | Cao | `val_loss` giảm đều nhưng model không trả lời được kiến thức phổ thông. | Tăng tỷ trọng **Wikipedia VI + Wikibooks + tài liệu giải thích** lên **35%** tổng tokens thay vì 4%. |
| **Cloud Ops** | **Kaggle ngắt phiên lúc 12h làm hỏng hoặc mất checkpoint** | **Cao** | Cao | Mất kết nối giữa lúc đang ghi file nặng `~565 MiB`. | Tự động dừng tại **`--max-wall-hours 10.5`**; chỉ ghi atomic (`.tmp -> rename`); giữ tối đa 2 bản checkpoint gần nhất để không vượt 20 GB `/kaggle/working`. |

---

## 2. Bảng Đánh đổi Kiến trúc (Architectural Tradeoffs)

Mỗi lựa chọn trong thiết kế River Long đều đánh đổi có chủ đích:

| Quyết định | Lựa chọn của River Long | Phương án thay thế | Ta ĐƯỢC gì? | Ta HY SINH gì? (Chấp nhận đánh đổi) |
| :--- | :--- | :--- | :--- | :--- |
| **Framework Rust** | **Burn `0.22.1`** | `Candle 0.11.1` / `tch-rs` | Thuần Rust 100%, đủ training stack (`AdamW`, accum, clip, scheduler), compile nhanh nhờ generic-free API. | Phải chấp nhận hệ sinh thái `0.22` còn mới, thiếu `GradScaler` tự động và một số tối ưu kernel chưa bằng PyTorch/Triton. |
| **Cấu trúc Code** | **1 Cargo crate, 10 module** *(Ponytail)* | Multi-crate workspace (4–10 crates) | Không boilerplate, không lỗi orphan trait, sửa và test cực nhanh ở quy mô `< 4,500 LOC`. | Khi dự án lớn lên $> 10\text{K LOC}$ sẽ cần tách crate *(đã gắn điều kiện `ponytail:` rõ ràng)*. |
| **Precision trên T4** | **FP32 Baseline** | `f16` tự chế hoặc thuê ngay A100 | Ổn định số học 100%, không cần `GradScaler`, không mất thời gian debug underflow `NaN`, vừa khít `5.81 GiB` ở `50M`. | Chậm hơn ~4.5× so với Tensor Core FP16/BF16 (~32–37h cho `50M` thay vì ~2h trên RTX 4090). |
| **Positional Encoding** | **RoPE** | Learned PE (GPT-2) / ALiBi | 0 tham số học, mã hóa khoảng cách tương đối tự nhiên, tổng quát hóa độ dài tốt hơn. | Code biến đổi cặp chiều phức tạp hơn cộng bảng vector Learned PE một chút. |
| **Normalization** | **Pre-RMSNorm** | Post-LayerNorm / Pre-LayerNorm | Nhanh hơn (bỏ mean & bias), huấn luyện ổn định không cần warmup quá dài. | Khác một chút so với sách giáo khoa Transformer 2017 dùng LayerNorm. |
| **FFN Activation** | **SwiGLU** ($3$ ma trận) | GELU MLP ($2$ ma trận) | Giảm Perplexity tốt hơn ở cùng ngân sách tham số, chuẩn mọi LLM hiện đại. | Tốn thêm activation memory cho nhánh gate và giảm `d_ff` xuống $\approx 2.67 d$ thay vì $4d$. |
| **Attention** | **MHA chuẩn** ($h_{\text{kv}} = h$) | GQA (`Meiiie-LLM`) / MQA | Đơn giản hóa code trên Burn (không cần `repeat_kv`), giữ tối đa dung lượng attention cho model nhỏ `10M`–`50M`. | KV-cache lớn hơn khi mở rộng context dài ở kích thước $\ge 100\text{M}$. |
| **Kiến trúc tổng thể** | **Transformer chuẩn tối giản** | `MeiiieV2` (`Engram`, `Canon-4`, `BlockAttnRes`, `NorMuon`) | Code sạch, dễ kiểm chứng đạo hàm 1-1, học đúng bản chất nền tảng LLM trước khi chạy đua mẹo SOTA. | Không tận dụng được vài phần trăm hiệu quả tham số/tốc độ mà các khối 2026 của `Meiiie` mang lại. |
| **Multi-GPU** | **Single T4 (`cuda:0`)** cho `10M`/`50M` | DDP trên `T4 ×2` (`burn-collective`) | Không tốn công debug đồng bộ gradient NCCL/collective, `50M` FP32 chỉ cần `5.81 GiB` (nằm gọn trong 1 card 16 GiB). | Chỉ dùng 1/2 sức mạnh phần cứng trong phiên Kaggle T4 ×2 (tăng tốc tối đa ~1.8× bị bỏ ngỏ cho Phase 2 nếu cần). |

---

## 3. Những Tính năng KHÔNG Khả thi trên Ngân sách & Phần cứng Hiện tại

Để giữ tính trung thực kỹ thuật (Mục 12 của đề bài), dự án tuyên bố rõ các giới hạn **bất khả thi** ở giai đoạn khởi đầu (Kaggle T4 Free / ngân sách < \$20):

1. **Huấn luyện mô hình `350M` (`341.89M` params) từ đầu trên Kaggle T4:**
   - Theo tính toán chính xác, `350M` cần `6.84B` tokens (`20N`). Ngay cả ở kịch bản lạc quan nhất trên T4 (FP32 = **`~1,577 giờ`**, FP16 = **`~344 giờ`**), con số này vượt quá quota 30h/tuần của Kaggle **từ 11 đến 52 tuần liên tục**, chưa kể ngưỡng VRAM `15.27+ GiB` ở `B=2` rất dễ OOM nếu thiếu Activation Checkpointing. Để train `350M` một cách nghiêm túc, bắt buộc phải thuê RTX 4090/A100 trong 40–90 giờ (`\$45–\$90+ USD`).
2. **Context Length dài ($\ge 4{,}096$ tokens) trên Burn thuần chưa có FlashAttention Backward:**
   - Ma trận attention chuẩn tốn bộ nhớ và tính toán $O(S^2)$. Tại $S=4096, h=8, B=4$, riêng tensor điểm chú ý (pre + post softmax) qua 12 layers ở FP32 đã tiêu tốn hàng chục GiB VRAM — vượt xa `16 GiB` của T4.
3. **Tự viết FlashAttention-2/3 Backward bằng CUDA/PTX từ con số 0:**
   - Viết kernel tiled SRAM backward đạt hiệu năng ngang cuBLAS/Triton bằng PTX/CubeCL là dự án nghiên cứu cấp độ thư viện hệ thống riêng biệt, vượt xa phạm vi học tập xây LLM đầu tay.
4. **Kỳ vọng mô hình `10M`–`50M` làm Trợ lý Hỏi đáp Bách khoa không Hallucination hay Suy luận Toán/Code:**
   - Với `49.30M` tham số, dung lượng lưu trữ tri thức (capacity) của mô hình có hạn. Ngay cả `Meiiie-350M` (lớn gấp 7× và đọc 4B tokens) cũng chỉ đạt `6%` ở bài kiểm tra nhân quả đời sống trước khi có tập dữ liệu giáo trình `VN-Edu`. Mục tiêu hợp lý của `50M` là **ngữ pháp tiếng Việt tự nhiên, hoàn thành văn bản mạch lạc cục bộ và làm chủ toàn bộ kỹ thuật hệ thống**.
5. **Post-training phức tạp (RLHF/PPO, DPO/SimPO, RLVR đa nhiệm) & Đa phương thức (Vision/Audio):**
   - Yêu cầu ít nhất 2–4 bản sao model trong VRAM (Actor + Reference + Reward/Critic) và tập dữ liệu preference chất lượng cao — không phù hợp với kiến trúc v1 của River Long.
