# ROADMAP: Lộ trình Triển khai 7 Milestones & Kiến thức Tiên quyết

**Tài liệu số:** 09 · **Phạm vi:** Lộ trình xây dựng từ con số 0 theo phương pháp lát cắt dọc Ponytail (Vertical-Slice Loop), định nghĩa hoàn thành (Definition of Done) cho từng milestone, chi phí GPU và danh sách kiến thức cần nắm trước mỗi giai đoạn.  
**Liên kết liên quan:** [PROJECT_PROPOSAL.md](../overview/PROJECT_PROPOSAL.md) · [MEIIIE_COMPARISON_AND_METHODOLOGY.md](../overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [CLOUD_INFRASTRUCTURE.md](../training/CLOUD_INFRASTRUCTURE.md)

---

## Tổng quan 7 Milestones (Ước tính 8–10 tuần tự học)

```mermaid
flowchart LR
    M0["M0: Rust + Burn CUDA Smoke Test (T4)"] --> M1["M1: VN Data Pipeline & BPE 16K"]
    M1 --> M2["M2: Transformer Core & Overfit Test"]
    M2 --> M3["M3: Training Engine & Atomic Resume"]
    M3 --> M4["M4: 10M Validation Run (Kaggle T4, $0)"]
    M4 --> M5["M5: 50M Flagship Run & Full Eval"]
    M5 --> M6["M6: Standalone Inference CLI & 100M Scale"]
```

---

## Chi tiết Từng Milestone & Kiến thức Cần nắm

### Milestone M0: Thiết lập Môi trường & Burn `0.22` CUDA Smoke Test
- **Mục tiêu:** Chứng minh toolchain Rust + `burn-cuda` chạy ổn định phép nhân ma trận và `.backward()` trên **Kaggle GPU T4 (`sm_75`)** trước khi viết code model lớn, đồng thời đo baseline tốc độ CPU (`burn-flex`) vs GPU (`burn-cuda`).
- **Deliverables:**
  - Khởi tạo Cargo project 1 crate `riverlong`, khóa `Cargo.lock` (`burn 0.22.1`, `serde`, `tracing`, `thiserror`, `anyhow`, `clap`).
  - Lệnh `riverlong bench` chạy 1 phép nhân ma trận + backward trên `Device::flex()` và `Device::cuda(0)`.
  - Notebook/script cài Rust & cache `target/` trên Kaggle.
- **Definition of Done (Pass Gate):**
  - Biên dịch xanh trên cả máy local (feature `cpu`) và Kaggle T4 (feature `cuda`).
  - `Device::cuda(0)` nhận đúng Tesla T4, chạy xong 50 bước warmup + benchmark không crash CubeCL JIT, ghi nhận tỷ lệ tăng tốc GPU/CPU.
- **Thời gian & Chi phí:** 3–5 ngày · **~1 giờ Kaggle T4 (\$0)**.
- **Kiến thức cần nắm trước M0:**
  - Cargo (`Cargo.toml`, `features`, `--release`, `CARGO_TARGET_DIR`).
  - Xử lý lỗi trong Rust (`Result`, `?`, `thiserror`, `anyhow`).
  - Khái niệm CUDA toolkit (`nvcc`), GPU compute capability (`sm_75` Turing), sự khác nhau giữa FP32 CUDA Cores và FP16 Tensor Cores.
  - Cách Burn `0.22` quản lý `Device` runtime và `device.autodiff()`.

---

### Milestone M1: Pipeline Dữ liệu Tiếng Việt & Tokenizer `16K`
- **Mục tiêu:** Xây dựng xong đường dẫn `Raw -> NFC/Clean -> Hash-First Split -> Exact Dedup -> Filter -> BPE 16K -> Binary Shards (.bin)` trên CPU bằng Rust.
- **Deliverables:**
  - `src/tokenizer.rs`: `ByteFallbackCodec` (`264`) cho unit test + huấn luyện/nạp `VN-BPE-16K` (`tokenizers 1.0.0`, NFC + ByteLevel).
  - `src/data.rs`: bộ lọc tiếng Việt (tỷ lệ dấu $\ge 12\%$, lọc webnovel convert, spam nhà cái, boilerplate), chia `train/val/test` bằng SHA-256 trước dedup, đóng gói shard `u16` + header 64-byte + `DATA_LEDGER.json`.
  - Upload bộ dataset sạch `~1B` tokens (`~1.86 GiB` `.bin`) lên Kaggle Input Dataset.
- **Definition of Done (Pass Gate):**
  - `roundtrip_exact == true` trên 1,000 đoạn văn tiếng Việt có đủ 6 thanh điệu.
  - Audit *Truyện Kiều*: `bytes/token >= 4.0` và tỷ lệ tách âm tiết hợp lý.
  - Xác nhận **`train_eval_overlap == 0`** bằng kiểm tra chéo hash tài liệu giữa `train.bin` và `val.bin`/`test.bin`.
- **Thời gian & Chi phí:** 1–1.5 tuần · **\$0** (chạy 100% trên CPU local hoặc Kaggle CPU).
- **Kiến thức cần nắm trước M1:**
  - Bảng mã UTF-8, phân biệt **Unicode NFC vs NFD** với nguyên âm có dấu tiếng Việt.
  - Thuật toán **Byte-Pair Encoding (BPE)** và lý do dùng Byte-Level để tránh `<unk>`.
  - Nguyên nhân gây **data leakage** khi chia tập ngẫu nhiên sau chunking vs chia theo hash ở cấp document.
  - Cách dùng `rayon::par_iter()` và `memmap2` đọc ghi nhị phân little-endian (`u16`).

---

### Milestone M2: Lõi Decoder-Only Transformer & Kiểm thử Toán học
- **Mục tiêu:** Cài đặt trọn vẹn 9 thành phần Transformer trong `src/model.rs` và `src/config.rs`, chứng minh tính đúng đắn toán học ở quy mô `1M` (`1,090,432` params) trên CPU.
- **Deliverables:**
  - `src/config.rs` (đọc TOML, tính chính xác `param_count()`, kiểm tra chia hết `d_model % n_heads`).
  - `src/model.rs` (`Embedding`, `RoPE`, `Causal MHA`, `Pre-RMSNorm`, `SwiGLU`, `Residual`, `Tied LM Head` tái sử dụng trọng số `tok_emb`).
  - Bộ test tích hợp: `test_param_count`, `test_finite_diff_grad`, `test_overfit_one_batch`.
- **Definition of Done (Pass Gate):**
  - `param_count()` khớp tuyệt đối `1,090,432`, `10,621,184`, `49,295,872`, `97,536,768`, `341,885,952` cho 5 file cấu hình.
  - **Test 1 (Overfit 1 micro-batch):** Loss giảm xuống **`< 0.05`** trên CPU trong $\le 400$ bước.
  - **Test 2 (Gradient Check):** Sai số finite-difference `< 1e-2` và **100% tham số** nhận được gradient hữu hạn khác `None`.
- **Thời gian & Chi phí:** 1–1.5 tuần · **\$0** (100% CPU `burn-flex`).
- **Kiến thức cần nắm trước M2:**
  - Đại số tensor 3D/4D (`[B, S, d]` $\leftrightarrow$ `[B, h, S, d_k]`), quy tắc transpose và contiguous memory.
  - Công thức toán học của **RoPE** (tần số $\theta_i$, cặp quay $\cos/\sin$), **Causal Mask**, **RMSNorm**, **SwiGLU**.
  - Nguyên lý **Weight Tying** và khởi tạo trọng số residual $1/\sqrt{2L}$.
  - Cách kiểm tra đạo hàm bằng sai phân hữu hạn (finite differences).

---

### Milestone M3: Training Engine & Atomic Checkpoint Resume
- **Mục tiêu:** Hoàn thiện vòng lặp training sản xuất (`src/optim.rs`, `src/train.rs`, `src/checkpoint.rs`, `src/logging.rs`, `src/eval.rs`) có khả năng chịu lỗi khi ngắt phiên cloud.
- **Deliverables:**
  - `MemmapDataset` với bước nhảy coprime stride + phép dịch `(x, y)` CLM.
  - `AdamW` + Warmup & Cosine Decay + `GradientsAccumulator` + Global Norm Clip (`1.0`) + Pre-step Non-finite Guard.
  - Atomic Checkpoint Manager (`.tmp -> rename`) + `--max-wall-hours` + `--resume`.
- **Definition of Done (Pass Gate):**
  - **Test 3 (Checkpoint Determinism):** Chạy liên tục 20 bước vs dừng ở bước 10 rồi `--resume` có sai lệch loss `< 1e-5` trên CPU (và `< 1e-4` trên GPU).
  - Kiểm thử giả lập `NaN` loss kích hoạt Pre-step Guard hủy cập nhật an toàn mà không làm hỏng trọng số.
  - `metrics.jsonl` ghi đủ 7 chỉ số; `riverlong bench` đo được tốc độ thực tế cho `10M` và `50M` trên Kaggle T4.
- **Thời gian & Chi phí:** 1–1.5 tuần · **~1–2 giờ Kaggle T4 (\$0)**.
- **Kiến thức cần nắm trước M3:**
  - Nguyên lý **Gradient Accumulation** (vì sao phải chia loss cho `GA` trước `.backward()`).
  - Cơ chế moment bậc 1 & bậc 2 ($m, v$) và decoupled weight decay trong **AdamW**.
  - Cách tính **Global L2 Norm** trên tập hợp các tensor tham số.
  - Cơ chế Atomic file write trên hệ thống tệp POSIX (`write tmp -> fsync -> rename`).

---

### Milestone M4: Validation Run `10M` trên Kaggle Free T4 (\$0)
- **Mục tiêu:** Huấn luyện thành công trọn vẹn lần đầu một mô hình tiếng Việt `10.62M` params với `212.42M` tokens để kiểm nghiệm hành vi thực tế của toàn hệ thống trước khi chạy `50M`.
- **Deliverables:**
  - Checkpoint hoàn chỉnh `riverlong-10m` tại `6,483` steps (`212.42M` tokens).
  - Báo cáo `EVAL_10M.md`: biểu đồ `train_loss`, `val_loss`, `PPL`, `BPC`, `grad_norm`, tốc độ tok/s & MFU thực đo, và log 50 prompt sinh văn bản mẫu.
- **Definition of Done (Pass Gate):**
  - Hoàn tất `6,483` steps trong **~2.2–3.7 giờ** trên 1× Kaggle T4 (FP32) không bị crash hay NaN.
  - `val_loss` giảm mượt xuống vùng **`~3.5–4.2`**; mô hình sinh được từ vựng tiếng Việt đúng dấu câu, đúng chính tả các từ phổ biến, `utf8_replacement_rate == 0`.
- **Thời gian & Chi phí:** 1 tuần (bao gồm phân tích kết quả & tinh chỉnh hyperparams) · **~3–4 giờ Kaggle T4 (\$0)**.
- **Kiến thức cần nắm trước M4:**
  - Cách đọc biểu đồ huấn luyện (phát hiện LR quá cao qua grad spikes, LR quá thấp qua loss phẳng, overfit qua phân kỳ train/val).
  - Cách tính **MFU** thực tế từ `tokens/sec` đo được.
  - Cách soi định tính văn bản sinh ra (nhận diện lỗi dữ liệu qua thói quen sinh chữ của model).

---

### Milestone M5: Flagship Run `50M` (~1B Tokens) & Đánh giá Toàn diện
- **Mục tiêu:** Huấn luyện mô hình chủ lực `49.30M` params trên **`~986M` tokens (~1B)** bằng cùng cấu trúc dữ liệu `16K` đã kiểm chứng, chạy trọn bộ 7 bài kiểm thử đánh giá.
- **Deliverables:**
  - Checkpoint `riverlong-50m` tại `15,044` steps (`985.92M` tokens).
  - Báo cáo đánh giá đầy đủ (Validation PPL theo 3 domain, `BPC`/`BPB`, 50 prompt probe, tỷ lệ lặp trigram, phân tích hallucination).
- **Definition of Done (Pass Gate):**
  - Hoàn tất `15,044` steps ổn định qua **3–4 phiên Kaggle T4 Free (`10.5h/phiên`, \$0)** bằng auto-resume **HOẶC** 1 phiên liên tục trên **RTX 4090 (~2 giờ, ~\$1.50 USD)**.
  - Đỉnh VRAM FP32 nằm gọn trong dự toán (`~5.8–7.8 GiB` tùy `micro_batch = 8..12`).
  - Đạt ngưỡng Test 5–7: `val_loss` cải thiện rõ rệt so với `10M`, `utf8_replacement_rate == 0`, `mean_repeated_trigram < 0.08` với sampling có repetition penalty, câu đơn tiếng Việt tự nhiên đúng ngữ pháp.
- **Thời gian & Chi phí:** 2 tuần · **\$0** (Kaggle Free 2 tuần quota) hoặc **~\$1.50–\$3.00 USD** (RTX 4090).
- **Kiến thức cần nắm trước M5:**
  - Quản trị checkpoint đa phiên trên cloud (kiểm chứng SHA-256, dọn đĩa `< 20 GB`).
  - Phương pháp đánh giá mô hình ngôn ngữ (phân biệt fluency bề mặt vs factual hallucination, tác động của `temperature`, `top_p`, `repetition_penalty`).

---

### Milestone M6: Standalone Inference CLI (`riverlong-infer`) & Lộ trình Mở rộng
- **Mục tiêu:** Đóng gói chương trình suy luận độc lập cực gọn chạy mượt trên CPU cá nhân, đồng thời mở khóa các thử nghiệm nâng cao (Phase 2) hoặc scale lên `100M` bằng đổi config TOML.
- **Deliverables:**
  - `src/infer.rs` & `src/bin/riverlong-infer.rs`: cài đặt **KV-Cache** cho từng layer, streaming từng token ra terminal, không kéo theo dependency training/parquet/CUDA khi build `--features cpu --bin riverlong-infer`.
  - *(Tùy chọn mở rộng)* Thử chạy `configs/100m_scale.toml` trên RTX 4090 (`~7.65h`, `~\$4–\$5 USD`) hoặc mở sổ nợ `ponytail:` thử nghiệm `QK-Norm`, `DynamicLossScaler`, `NorMuon`, `GQA`.
- **Definition of Done (Pass Gate):**
  - Binary `riverlong-infer` chạy độc lập hoàn toàn từ file trọng số `50M` + `tokenizer.json`, có **KV-cache** kiểm chứng đầu ra **khớp 100% từng token** với forward pass không cache (greedy decoding).
  - Tốc độ sinh trên CPU cá nhân đạt tính tương tác mượt (mục tiêu $\ge 15\text{–}30\text{ tok/s}$ cho `50M` FP32).
- **Thời gian & Chi phí:** 1 tuần · **\$0** (nếu dừng ở `50M` inference) hoặc **~\$4–\$7 USD** (nếu scale thêm `100M`).
- **Kiến thức cần nắm trước M6:**
  - Thuật toán **KV-Cache** (tách pha *Prefill* và pha *Decode* từng token, cập nhật vị trí `offset` cho RoPE!).
  - Các thuật toán **Decoding / Sampling**: Greedy, Temperature scaling, Top-k, Top-p (Nucleus filtering), Repetition Penalty.
  - Biên dịch tối ưu binary Rust (`--release`, `lto = "thin"`, `target-cpu=native` cho local inference).
