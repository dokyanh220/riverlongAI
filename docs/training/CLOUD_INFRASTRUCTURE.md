# CLOUD INFRASTRUCTURE: Vận hành Kaggle T4 & Cloud GPU Giá rẻ

**Tài liệu số:** 07 · **Phạm vi:** Hạ tầng khởi đầu Kaggle GPU T4 miễn phí, hướng dẫn thiết lập Rust + CUDA trên Linux, chiến lược cache build, quản lý dataset & checkpoint chống ngắt phiên, giám sát GPU/VRAM, benchmark CPU vs GPU, quy trình dùng chung 1 codebase local/cloud và bảng giá nâng cấp Vast.ai/RunPod.  
**Liên kết liên quan:** [TECHNICAL_ARCHITECTURE.md](../architecture/TECHNICAL_ARCHITECTURE.md) · [TRAINING_STRATEGY.md](../training/TRAINING_STRATEGY.md) · [ROADMAP.md](../overview/ROADMAP.md)

---

## 1. Hồ sơ Phần cứng & Giới hạn Thực tế của Kaggle Free

Kaggle Notebooks cung cấp cấu hình miễn phí rất hào phóng cho người tự học, nhưng có 4 giới hạn cứng cần thiết kế hệ thống xoay quanh:

| Thông số | Giá trị thực tế (2025–2026) | Ý nghĩa thiết kế cho River Long |
| :--- | :--- | :--- |
| **GPU Accelerator** | **NVIDIA Tesla T4 ×2** (kiến trúc Turing `sm_75`) | Mỗi card có **16 GiB VRAM** (tổng 32 GiB). Hỗ trợ tốt FP32 (`8.1 TFLOPS`) và FP16 Tensor Core (`65 TFLOPS`), **không hỗ trợ BF16 Tensor Core**. |
| **Quota Hàng tuần** | **30 giờ / tuần** (rolling reset) | Tiêu hao 1:1 theo thời gian chạy bất kể dùng 1 hay 2 GPU. Tuyệt đối **không dùng GPU để preprocess dữ liệu hay compile lâu không cần thiết**. |
| **Giới hạn 1 Phiên** | Tối đa **12 giờ** liên tục (commit / background) | Cài `--max-wall-hours 10.5` để dừng êm, lưu atomic checkpoint trước giờ thứ 11 (giữ 1.5h đệm an toàn). |
| **Idle Timeout** | **20–60 phút** nếu chạy interactive không thao tác | Mọi đợt train chính (`10M`, `50M`) phải chạy qua **Save & Run All (Commit)** hoặc script nền không phụ thuộc trình duyệt mở. |
| **CPU & Host RAM** | **4 vCPU cores**, **~29–30 GB RAM** | Dư sức chứa `16–26 GB` RAM cho mmap `.bin` + serialize checkpoint; nhưng compile Rust lần đầu trên 4 core sẽ mất vài phút. |
| **Ổ cứng `/kaggle/working`** | **~20 GB** dữ liệu lưu ra sau khi kết thúc phiên | **KHÔNG đặt dữ liệu raw hay `target/` nặng vào `/kaggle/working`**. Đặt `.bin` ở `/kaggle/input/` (read-only), giữ checkpoint mới nhất $\le 2$ bản trong `/kaggle/working`. |
| **Driver & CUDA** | Driver data-center hỗ trợ **CUDA 12.x** (tùy rolling image) | Xác minh `nvidia-smi` và `nvcc --version` ở ô đầu tiên của mọi notebook. |

---

## 2. Quy trình Cài đặt Rust Toolchain & CUDA trên Linux Cloud

Trên Kaggle (Ubuntu/Debian container) hoặc VM Vast.ai/RunPod:

### Bước 1: Kiểm tra CUDA & Compute Capability (`sm_75`)
```bash
nvidia-smi
nvcc --version
which nvcc
```
Nếu `nvcc` chưa nằm trong `PATH`, xuất biến môi trường trỏ tới `/usr/local/cuda/bin` và `/usr/local/cuda/lib64` (`LD_LIBRARY_PATH`).

### Bước 2: Cài Rust Toolchain (`rustup`) không cần tương tác
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
source "$HOME/.cargo/env"
rustc --version
cargo --version
```

### Bước 3: Chiến lược Cache Build tránh mất 5–10 phút mỗi Phiên Kaggle
4 vCPU của Kaggle biên dịch toàn bộ cây dependency của `burn-cuda` + `CubeCL` từ đầu có thể mất **6–12 phút** (đốt oan quota GPU mỗi lần khởi động lại!). Cách khắc phục:
1. **Cách 1 (Khuyến nghị):** Build sẵn binary `riverlong` (với `--features cuda` và `--target x86_64-unknown-linux-gnu`) trên máy Linux local có CUDA cùng phiên bản (hoặc trong 1 phiên Kaggle CPU/GPU đầu tiên), sau đó nén tệp thực thi + `target/release/riverlong` (hoặc `CARGO_HOME` registry cache) đẩy lên một **Private Kaggle Dataset** (`riverlong-bin-cache`). Ở các phiên train sau, chỉ cần copy từ `/kaggle/input/riverlong-bin-cache/riverlong` vào `/tmp/riverlong`, `chmod +x` và chạy **trong 3 giây**.
2. **Cách 2 (Nếu code thay đổi liên tục):** Lưu thư mục `~/.cargo/registry` và `target/` nén `.tar.zst` để giải nén vào `/tmp/cargo_target` (`CARGO_TARGET_DIR=/tmp/cargo_target`) nhằm chỉ compile phần code `src/` thay đổi (~10–20 giây) thay vì compile lại cả Burn/CubeCL, và giữ `/kaggle/working` sạch sẽ dưới ngưỡng 20 GB.

---

## 3. Quản lý Dữ liệu, Lưu Checkpoint & Khôi phục khi Ngắt phiên

### 3.1. Quản lý Dữ liệu (`Input` vs `Working`)
- **Nơi chứa dữ liệu đã đóng gói (`.bin`):** Tạo trước trên máy cá nhân hoặc phiên **Kaggle CPU** (không tốn quota GPU 30h/tuần!), upload `train.bin`, `val.bin`, `test.bin`, `tokenizer.json`, `DATA_LEDGER.json` thành **Kaggle Dataset** read-only.
- Khi train GPU, đọc trực tiếp từ `/kaggle/input/riverlong-vn-1b/` qua `mmap` (0 byte copy vào `/kaggle/working`).

### 3.2. Chu trình Lưu & Khôi phục Checkpoint (Auto-Resume Workflow)

```mermaid
sequenceDiagram
    participant K_IN as Kaggle Input (Prev Ckpt + Data .bin)
    participant TRN as Rust Trainer (Burn CUDA)
    participant K_OUT as /kaggle/working/ckpt_latest

    Note over TRN: Phiên N khởi động
    TRN->>K_IN: Mount read-only data.bin + checkpoint phiên N-1
    TRN->>TRN: Restore weights, AdamW, LR step, RNG, data_cursor
    loop Tới 10.5 giờ hoặc hết max_steps
        TRN->>TRN: Train steps + Eval định kỳ
        TRN->>K_OUT: Atomic write mỗi 1000 steps (.tmp -> rename)
    end
    Note over TRN: Chạm mốc --max-wall-hours 10.5
    TRN->>K_OUT: Lưu checkpoint cuối + xóa bản cũ (giữ tối đa 2 bản)
    Note over K_OUT: Lưu làm Kaggle Dataset Output cho Phiên N+1
```

- **Quy tắc dọn dẹp đĩa (Disk Cap Guard):** Mỗi checkpoint của `50M` FP32 (model `188 MiB` + AdamW `m, v` `376 MiB` + metadata) nặng khoảng **`~565 MiB`**. Script/trainer chỉ giữ tối đa **2 checkpoint gần nhất** (`ckpt_prev` và `ckpt_latest`) trong `/kaggle/working` (~1.13 GB), hoàn toàn an toàn trong giới hạn 20 GB của Kaggle.
- **Lệnh khôi phục liền mạch:**
  ```bash
  /tmp/riverlong train \
    --config configs/50m_starter.toml \
    --resume /kaggle/input/riverlong-ckpt-s1/ckpt_latest \
    --output-dir /kaggle/working/run_50m \
    --max-wall-hours 10.5
  ```

---

## 4. Giám sát GPU, VRAM và Benchmark CPU vs GPU

### 4.1. Giám sát Tài nguyên GPU thời gian thực
Khi chạy nền hoặc trong cell song song, ghi log telemetry GPU mỗi 10 giây bằng `nvidia-smi`:
```bash
nvidia-smi dmon -s pucvmet -d 10 -o TD > /kaggle/working/gpu_dmon.log &
```
Các cột cần soi:
- `sm` (SM Utilization %): Mục tiêu đạt **> 85%** khi training `50M`. Nếu dưới 50%, dấu hiệu bị nghẽn ở `micro_batch` quá nhỏ hoặc data loader đọc chậm.
- `mem` / `fb` (VRAM Used MB): Kiểm tra đỉnh VRAM thực tế so với dự toán `5.81 GiB` của `50M` FP32. Nếu dư > 8 GiB, cân nhắc tăng `micro_batch` từ `8` lên `12` (`7.75 GiB`) để tăng thông lượng GPU.
- `pwr` & `temp`: Đảm bảo T4 (~70W TDP) không bị thermal throttle.

Đồng thời, module `logging.rs` của Rust ghi ra `metrics.jsonl` sau mỗi `log_interval` bước gồm: `step`, `loss`, `grad_norm`, `lr`, `tokens_per_sec`, `step_ms`, `achieved_tflops`, `mfu_pct`.

### 4.2. Quy trình Benchmark CPU (`burn-flex`) vs GPU (`burn-cuda`)
Xây dựng lệnh con `riverlong bench --config configs/10m_kaggle_t4.toml --steps 50` chạy 10 bước warmup (để CubeCL JIT biên dịch và cache kernel) rồi đo trung bình 40 bước tiếp theo trên cùng dữ liệu giả lập:
- **CPU Local / Kaggle CPU (`--device flex`):** Dự kiến chỉ đạt vài trăm đến ~1,500 tok/s ở `10M` (chủ yếu dùng để chứng minh code chạy đúng, không dùng để train dài).
- **Kaggle GPU T4 (`--device cuda:0` FP32):** Kiểm chứng tốc độ đạt ngưỡng mục tiêu tính toán (~`25,000`–`37,000` tok/s ở `10M`; ~`7,000`–`8,500` tok/s ở `50M`) trước khi bấm chạy full run.

---

## 5. Quy trình 1 Codebase duy nhất cho Local Dev & Cloud Training

Không tách nhánh code riêng cho Windows và Linux. Toàn bộ khác biệt giữa máy cá nhân và máy chủ GPU được điều khiển qua **2 lớp cấu hình**:

1. **Tầng biên dịch (`Cargo features`):**
   - Local laptop (Windows/macOS/Linux không có NVIDIA GPU):
     ```bash
     cargo test --features cpu
     cargo run --features cpu -- train --config configs/1m_cpu_smoke.toml
     ```
   - Cloud Linux có NVIDIA CUDA (Kaggle / Vast.ai / RunPod):
     ```bash
     cargo build --release --features "cuda,data" --bin riverlong
     ```
2. **Tầng chạy (`TOML Config` + `--device`):**
   - Trong `src/config.rs`, trường `device = "auto"` tự chọn `Device::cuda(0)` nếu biên dịch với feature `cuda` và phát hiện GPU, ngược lại fallback về `Device::flex()` (CPU).
   - Đường dẫn `data_dir` và `output_dir` có thể ghi đè qua cờ CLI (`--data-dir /kaggle/input/...`), giữ file `configs/50m_starter.toml` hoàn toàn không phụ thuộc đường dẫn máy.

---

## 6. Lộ trình Mở rộng sang Cloud GPU Trả phí Giá rẻ (Vast.ai / RunPod)

Khi bạn muốn hoàn thành mốc **`50M` trong 1 buổi tối (~2 giờ)** hoặc mở rộng sang **`100M`** (tốn ~133.5h trên T4 FP32 — bất khả thi trên Kaggle Free), có thể thuê GPU theo giờ có hỗ trợ **BF16 gốc (`sm_80+`)**:

| Nền tảng & GPU | VRAM | Giá tham khảo (2026) | Thời gian `50M` (~1B tok) | Chi phí `50M` ước tính | Thời gian `100M` (~1.95B tok) | Chi phí `100M` ước tính |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kaggle T4 Free** (FP32) | 16 GiB | **\$0 / giờ** | ~32.2–37.6 giờ | **\$0** | ~133.5 giờ *(không hợp lý)* | \$0 *(quá 4 tuần)* |
| **Vast.ai T4** (FP32) | 16 GiB | ~\$0.08–\$0.18 / giờ | ~32–37 giờ | ~\$3.00–\$6.00 | ~133 giờ | ~\$12–\$22 |
| **Vast.ai RTX 3090** (BF16) | 24 GiB | ~\$0.09–\$0.30 *(~0.21)* | ~4.3 giờ | **~\$0.90–\$1.30** | ~17.8 giờ | **~\$3.70–\$5.30** |
| **Vast.ai / RunPod L4** (BF16) | 24 GiB | ~\$0.25–\$0.65 | ~2.5 giờ | ~\$0.80–\$1.50 | ~10.4 giờ | ~\$3.00–\$5.50 |
| **Vast.ai / RunPod RTX 4090** (BF16) | 24 GiB | ~\$0.34–\$0.74 *(~0.47)* | **~1.9–2.2 giờ** | **~\$1.00–\$1.50** | **~7.65 giờ** | **~\$3.60–\$5.00** |
| **Vast.ai / RunPod A100** (BF16) | 40/80 GiB | ~\$0.92–\$1.89 | ~0.84 giờ | ~\$1.00–\$1.60 | ~3.47 giờ | ~\$3.20–\$5.50 |

*(Ghi chú: Giá Vast.ai/RunPod biến động theo cung cầu thị trường tại thời điểm thuê và chưa bao gồm vài xu phí lưu trữ đĩa nếu giữ volume lâu; luôn tải checkpoint về máy hoặc HuggingFace Private ngay sau khi dừng instance).*
