# TECHNICAL ARCHITECTURE: Rust ML Stack & Clean Architecture

**Tài liệu số:** 03 · **Phạm vi:** Đánh giá thực tế hệ sinh thái Rust ML (phiên bản 2026), chọn framework chính, chính sách tách biệt Python phụ trợ, và thiết kế Clean Architecture 10 phân hệ trên một Cargo crate tinh gọn.  
**Liên kết liên quan:** [PROJECT_PROPOSAL.md](../overview/PROJECT_PROPOSAL.md) · [MEIIIE_COMPARISON_AND_METHODOLOGY.md](../overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md)

---

## 1. Đánh giá và So sánh 9 Thư viện Rust (Kiểm chứng 2026)

Để tuân thủ nguyên tắc *không bịa khả năng thư viện*, mọi đánh giá dưới đây dựa trên phiên bản và API thực tế ghi nhận trên `crates.io` và kho mã nguồn của từng dự án trong năm 2026:

### 1.1. Bảng so sánh 3 Framework Deep Learning cốt lõi

| Tiêu chí đánh giá | **Burn `v0.22.1`** *(Tháng 10/2026)* | **Candle `v0.11.1`** (`candle-core`/`nn`) | **`tch-rs` (`tch` `v0.26.x`)** |
| :--- | :--- | :--- | :--- |
| **1. Training from Scratch** | **Rất tốt.** Có sẵn module `optim`, `lr_scheduler`, `grad_clipping`, `GradientsAccumulator`, `burn-store` và vòng lặp train thuần Rust. | **Hạn chế.** Thiết kế ưu tiên inference; tự train LLM phải viết tay nhiều hạ tầng (accum, clip, scheduler, save optimizer state). | **Đầy đủ nhất** về mặt tính năng (vì là PyTorch C++), nhưng vi phạm ràng buộc không dùng PyTorch. |
| **2. Autograd** | **Tốt.** Runtime `device.autodiff()` (bỏ generic `<B: Backend>` từ v0.22), phủ đủ op cho Transformer chuẩn. | **Trung bình.** Tape-based `.backward()`, nhưng một số phép indexing/reduction đặc thù dễ thiếu backward op. | **Hoàn chỉnh** (`libtorch` C++ autograd engine). |
| **3. GPU Acceleration** | **Tốt.** Qua **CubeCL** (`CubeK` unified kernels, kernel fusion, autotuning, multi-stream). | **Tốt cho inference.** Dùng `cudarc` + custom CUDA kernels tối ưu cho forward/KV-cache. | **Rất tốt** (cuBLAS, cuDNN, FlashAttention C++). |
| **4. CUDA & T4 (`sm_75`)** | **`burn-cuda` hỗ trợ `sm_75` (Turing)**, có WMMA `f16` và `f32`; cần smoke test kỹ `0.22` trên T4. | Hỗ trợ CUDA `sm_75` với `f32`/`f16`; `candle-flash-attn` chủ yếu nhắm Ampere+ (`sm_80+`) và forward pass. | Hỗ trợ CUDA `11.8/12.x` qua bản build `libtorch` (~2 GB). |
| **5. Optimizer Support** | Có sẵn `AdamWConfig`, `SgdConfig`, `GradientsAccumulator`, `GradientClippingConfig::Norm`. | Có `AdamW`, `SGD`, nhưng thiếu `clip_grad_norm_` toàn cục và scheduler tích hợp sẵn. | Đủ mọi optimizer của PyTorch (`AdamW`, `GradScaler`). |
| **6. Tensor Operations** | Đầy đủ ops cho Transformer, `RmsNorm`, `RotaryEncoding`; CPU dùng `burn-flex` thuần Rust (thay `burn-ndarray`). | Đủ ops cơ bản, hỗ trợ `safetensors` rất mượt; thiếu vài tiện ích training. | Toàn bộ `ATen` tensor ops. |
| **7. Tính ổn định** | **Trung bình–Khá.** `v0.22` là bản đại tu lớn (bỏ generic backend, đổi format mặc định sang `burnpack`), cần chốt lockfile `Cargo.lock`. | **Khá ổn định** cho inference; đường dẫn training ít được cộng đồng kiểm thử ở quy mô dài ngày. | **Cao** ở tầng C++, nhưng **dễ gãy khi build/deploy** do phụ thuộc ABI `libtorch` & `LD_LIBRARY_PATH`. |
| **8. Độ phù hợp dự án** | **Cao nhất (8.5/10).** Thuần Rust 100%, tốc độ compile lại model tăng ~14.7× ở v0.22, phù hợp rèn luyện AI Systems. | **Trung bình (5.5/10).** Chỉ hợp làm engine inference dự phòng hoặc model cực nhỏ. | **Không đạt (0/10).** Trái yêu cầu bắt buộc *"không dùng PyTorch trong forward, backward, optimizer, training loop"*. |

### 1.2. Đánh giá 6 Thư viện Hỗ trợ & Hệ thống

| Crate | Phiên bản 2026 | Vai trò đánh giá | Quyết định cho River Long |
| :--- | :---: | :--- | :--- |
| **`tokenizers`** | **`1.0.0`** *(nhánh cũ `0.23.x`)* | Thư viện HuggingFace chuẩn viết bằng Rust. Feature `train` cho phép train **BPE** và **Unigram** từ đầu; v1.0 có SIMD `tk_encode`, `CompiledTokenizer`, `NFC`, `ByteLevel`. | **CHỌN.** Xương sống cho tokenizer tiếng Việt (không tự viết lại thuật toán BPE vốn dễ sai edge-case UTF-8). |
| **`ndarray`** | **`0.17.2`** | Mảng đa chiều CPU thuần Rust. Không có autograd, không có CUDA GPU. | **LOẠI BỎ (YAGNI).** Burn `0.22` đã có sẵn `burn-flex` chạy CPU thuần Rust đồng nhất API với GPU. |
| **`rayon`** | **`1.12.0`** | Data-parallelism đa luồng CPU (`par_iter`). Cực kỳ ổn định, không overhead runtime. | **CHỌN** (sau feature `data`). Tăng tốc lọc văn bản, băm SHA-256, dedup và tokenize hàng triệu dòng. |
| **`tokio`** | **`1.54.1`** *(lưu ý `1.54.0` bị yank)* | Async I/O runtime (epoll/kqueue). | **KHÔNG ĐƯA VÀO CORE (YAGNI).** Training GPU là vòng lặp đồng bộ compute-bound; tiền xử lý là CPU-bound (`rayon`). Dùng `tokio` chỉ làm phức tạp code mà không tăng tốc GPU. *(Chỉ thêm nếu tương lai xây HTTP server).* |
| **`serde`** | **`1.0.229`** | Chuẩn hóa serialize/deserialize struct Rust (`toml`, `serde_json`). | **CHỌN.** Đọc config TOML, ghi `DATA_LEDGER.json`, manifest checkpoint và log đánh giá. |
| **`tracing`** | **`0.1.x`** *(+ `tracing-subscriber` `0.3.23`)* | Logging có cấu trúc theo span/event, xuất cả terminal lẫn file JSONL. | **CHỌN.** Theo dõi loss, gradient norm, tokens/sec, VRAM và trace lỗi pipeline. |

*Các crate phụ trợ tối giản khác (đều phổ thông, ít rủi ro):* `unicode-normalization` (chuẩn hóa NFC), `memmap2` (đọc binary shard không tốn RAM), `sha2` (hash chống leak & dedup), `rand` + `rand_chacha` (seed tái lập được), `thiserror` + `anyhow` (xử lý lỗi), `clap` (CLI), `parquet` (chỉ bật khi chạy `data` prep để đọc FineWeb-2/HPLT).

---

## 2. Lý do chọn Burn `0.22.1` & Những Giới hạn Trung thực

### Vì sao chọn Burn `0.22.1`?
1. **Thuần Rust từ trên xuống dưới:** Không có Python interpreter, không có `libtorch.so`. Bạn thực sự học cách tổ chức Tensor, Autodiff, Optimizer và CUDA JIT (`CubeCL`) trong hệ sinh thái Rust.
2. **Giải quyết điểm nghẽn lịch sử của Rust ML (Generic Hell & Compile Time):** Trước `0.22`, mọi struct Transformer phải mang `<B: Backend>` đi khắp codebase khiến sửa 1 dòng trong model mất hàng chục giây đến vài phút compile lại. Burn `0.22` chuyển `Device` và `autodiff()` sang runtime state, rút ngắn thời gian rebuild model đến **~14.7×** — rất quan trọng khi thử nghiệm kiến trúc.
3. **Một codebase — nhiều phần cứng:** Chỉ đổi cấu hình `Device` lúc khởi chạy: `Device::flex()` trên laptop Windows/macOS để chạy unit test CPU, hoặc `Device::cuda(0)` trên Linux Kaggle T4 để huấn luyện GPU.
4. **Đủ công cụ cho Training Loop:** Có sẵn `AdamWConfig`, `GradientsAccumulator`, `GradientClippingConfig::Norm`, `CosineAnnealingLrSchedulerConfig`, `RmsNormConfig`, `RotaryEncodingConfig`, và `burn-store` (`burnpack` / `safetensors`).

### Những giới hạn thực tế của Burn `0.22.1` phải đối mặt (Không tô hồng)
1. **Chưa có `GradScaler` tự động kiểu `torch.amp.GradScaler`:**
   - Khi chạy thuần `f16` trên T4 (`sm_75`), các giá trị gradient nhỏ ($\approx 10^{-5}$–$10^{-7}$) dễ bị underflow thành `0.0` hoặc tràn thành `NaN` trong AdamW. Mặt khác, **NVIDIA T4 (Turing) không có Tensor Core `bf16`**.
   - **Giải pháp thực tế:** Giai đoạn 1 trên Kaggle T4 (`1M`, `10M`, `50M`), sử dụng **FP32 thuần** làm baseline ổn định 100% (vừa khít 5.81 GiB VRAM ở 50M!). Ở Phase 2, hoặc tự viết `DynamicLossScaler` bằng Rust trên `f16` và kiểm chứng khắt khe, hoặc chạy **BF16 gốc** trên RTX 3090/4090/L4/A100 (`sm_80+`).
2. **Không có macro tự động cho Weight Tying:**
   - Burn `nn::Linear` không tự động chia sẻ trọng số với `nn::Embedding`.
   - **Cách cài đặt tường minh:** Trong `Model::forward()`, giữ `token_emb: Embedding` làm tham số gốc duy nhất, còn phép chiếu đầu ra tính trực tiếp `hidden.matmul(self.token_emb.weight.val().transpose().unsqueeze())` (hoặc reshape 2D `[B*S, d] @ [d, V]`). Bằng cách này đồ thị autograd tự động cộng dồn gradient từ cả Embedding lẫn LM Head về cùng một tensor trọng số.
3. **Rủi ro từ phiên bản mới `0.22` & CubeCL trên `sm_75`:**
   - Burn `0.22` là thay đổi API lớn (thay `burn-ndarray` bằng `burn-flex`, chuyển checkpoint sang `burnpack`), và CubeCL vẫn ghi nhận một số edge case về unrolling/precision trên Turing `sm_75`. Vì vậy, **Milestone M0 bắt buộc phải chạy Smoke Test trên Kaggle T4 thật** trước khi viết tiếp các module lớn.

---

## 3. Chính sách Tách biệt Python Phụ trợ

- **Đường dẫn cấm Python 100%:** Toàn bộ data cleaning, BPE training, binary packing, forward pass, loss, backward pass, optimizer, checkpointing, validation và CLI inference **viết 100% bằng Rust**.
- **Vai trò phụ trợ duy nhất được phép (nếu thực sự cần):**
  - Chạy script phân tích ngoại tuyến (ví dụ đọc file `metrics.jsonl` để vẽ đồ thị Loss/Perplexity bằng matplotlib, hoặc tải file `.parquet` từ HuggingFace Hub nếu cần script tải đơn giản trước khi đưa vào Rust binary).
  - Mọi file phụ trợ như vậy (nếu có) phải nằm ngoài đường dẫn build Cargo và không bao giờ được gọi từ quy trình training hay inference.

---

## 4. Kiến trúc Phần mềm: Clean Architecture & Kỷ luật Ponytail

Đối chiếu với `Meiiie-LLM` (~100+ file), chúng ta áp dụng **Clean Architecture với Separation of Concerns chặt chẽ** cho đủ **10 phân hệ** theo yêu cầu, nhưng gói gọn trong **1 Cargo crate (`riverlong`)** trên 1 đồ thị phụ thuộc một chiều (DAG) để tránh boilerplate vô ích ở Ngày 1.

### 4.1. Sơ đồ Phụ thuộc 10 Module (One-Way DAG)

```mermaid
flowchart TD
    CFG["config.rs (TOML + Serde + Validation)"]
    LOG["logging.rs (Tracing + JSONL Telemetry)"]
    TOK["tokenizer.rs (HF tokenizers 1.0 + ByteFallback)"]
    DATA["data.rs (NFC + Clean + SHA256 Dedup + Mmap Shard)"]
    MDL["model.rs (Decoder Transformer: Burn 0.22)"]
    OPT["optim.rs (AdamW + Warmup/Cosine + Clip + Guard)"]
    CKPT["checkpoint.rs (Atomic burnpack + State + Resume)"]
    EVAL["eval.rs (Val Loss + BPC/BPB + Probes + Surface)"]
    TRN["train.rs (CLM Loop + GradAccum + Wall-Clock Stop)"]
    INF["infer.rs (Standalone KV-Cache + Top-p Sampling)"]

    BIN_TRN["bin/riverlong.rs (CLI: prep, train, eval, bench)"]
    BIN_INF["bin/riverlong-infer.rs (Standalone Inference CLI)"]

    CFG --> MDL
    CFG --> TRN
    CFG --> INF
    TOK --> DATA
    TOK --> EVAL
    TOK --> INF
    MDL --> EVAL
    MDL --> TRN
    MDL --> CKPT
    MDL --> INF
    OPT --> TRN
    OPT --> CKPT
    DATA --> TRN
    DATA --> EVAL
    CKPT --> TRN
    CKPT --> INF
    EVAL --> TRN
    LOG --> TRN

    BIN_TRN --> DATA
    BIN_TRN --> TRN
    BIN_TRN --> EVAL
    BIN_INF --> INF
```

### 4.2. Cấu trúc Thư mục Dự kiến (Khi bắt đầu code ở giai đoạn sau)

```text
riverlong/
├── Cargo.toml                   # 1 crate, feature flags: cpu (burn-flex), cuda (burn-cuda), data (parquet/rayon)
├── Cargo.lock                   # Khóa chặt phiên bản Burn 0.22.1 & tokenizers 1.0.0
├── configs/
│   ├── 1m_cpu_smoke.toml        # Config chuẩn kiểm thử local CPU
│   ├── 10m_kaggle_t4.toml       # Validation run trên Kaggle T4
│   ├── 50m_starter.toml         # Flagship starter model
│   └── 100m_scale.toml          # Scale-up trên RTX 4090 (không đổi code)
├── docs/                        # Bộ tài liệu proposal hiện tại
├── src/
│   ├── lib.rs                   # Export public API rõ ràng giữa các module
│   ├── error.rs                 # RiverLongError (thiserror) cho từng phân hệ
│   ├── config.rs                # 1. Configuration (TOML + invariants validation)
│   ├── logging.rs               # 2. Logging (tracing stdout + metrics.jsonl)
│   ├── tokenizer.rs             # 3. Tokenizer (BPE 16K + ByteFallbackCodec 264)
│   ├── data.rs                  # 4. Data Processing + Mmap Coprime Loader (behind cfg/feature)
│   ├── model.rs                 # 5. Model (Pre-RMSNorm, RoPE, MHA, SwiGLU, Tied Head)
│   ├── optim.rs                 # 6. Optimizer (AdamW, Warmup+Cosine, Clip, Non-finite Guard)
│   ├── checkpoint.rs            # 7. Checkpoint Manager (Atomic .tmp -> rename)
│   ├── eval.rs                  # 8. Evaluation (Overfit, GradCheck, BPC/BPB, Probes)
│   ├── train.rs                 # 9. Training Pipeline (CLM Shift, GradAccum, Val Loop)
│   ├── infer.rs                 # 10. Inference (KV-Cache + Top-p/Temperature/RepPenalty)
│   └── bin/
│       ├── riverlong.rs         # Binary tổng cho prep/train/eval/bench
│       └── riverlong-infer.rs   # Binary inference độc lập (chỉ compile config+tok+model+ckpt+infer)
└── tests/
    ├── integration_overfit.rs   # Test overfit 1 micro-batch & finite-difference gradient
    └── integration_resume.rs    # Test dừng bước t -> resume khớp loss bước t+1
```

*`// ponytail: single-crate layout; split into Cargo workspace (riverlong-core, riverlong-data, riverlong-train, riverlong-cli) when incremental compile exceeds ~15s or riverlong-core needs independent publishing.`*

### 4.3. Tiêu chuẩn Thiết kế Bắt buộc cho Code Rust
1. **Không hardcode siêu tham số:** Mọi thông số (`vocab_size`, `n_layers`, `d_model`, `n_heads`, `ffn_hidden`, `max_seq_len`, `lr`, `grad_accum`, `seed`) đều đọc từ TOML và kiểm tra tính hợp lệ ngay lúc khởi tạo (`d_model % n_heads == 0`, `(d_model / n_heads) % 2 == 0` cho RoPE, `micro_batch >= 1`).
2. **Feature-Gated Binaries (Tách biệt Inference độc lập):**
   - Build training trên GPU: `cargo build --release --features "cuda,data" --bin riverlong`
   - Build inference độc lập trên máy cá nhân CPU (nhẹ, không kéo `parquet` hay `cuda`): `cargo build --release --no-default-features --features cpu --bin riverlong-infer`
3. **Xử lý lỗi rõ ràng (Type-safe Error Handling):** Không dùng `.unwrap()` trong luồng production; mỗi phân hệ trả về biến thể có ngữ cảnh trong `RiverLongError` (ví dụ `ConfigInvalid`, `ShapeMismatch`, `NonFiniteLoss`, `CheckpointCorrupted`, `IoError`).
4. **Reproducibility (Khả năng tái lập):** Truyền một `seed: u64` duy nhất từ TOML xuống cả `StdRng`/`ChaCha8Rng` (data shuffling/init), Burn `Device` seed và `sampling` seed.
5. **Chiến lược Kiểm thử 2 tầng:**
   - **Unit Tests (trong từng `src/*.rs`):** Kiểm tra công thức RoPE, shape Causal Mask, chuẩn hóa NFC tiếng Việt, phép dịch chuỗi `(x, y)` trong loader, và tổng số tham số của `ModelConfig::param_count()`.
   - **Integration Tests (`tests/`):** Kiểm tra `overfit_one_batch` (loss `< 0.05`), `finite_diff_grad_check`, và `checkpoint_resume_determinism` trên backend CPU `burn-flex`.
