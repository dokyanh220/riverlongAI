# TRAINING STRATEGY: Pipeline Huấn luyện Causal LM Thuần Rust

**Tài liệu số:** 06 · **Phạm vi:** Thiết kế chi tiết 12 thành phần của vòng lặp training trên Burn `0.22.1`, cơ chế dịch chuyển chuỗi Causal Language Modeling (`"Tôi đang học"` $\rightarrow$ `"đang học Rust"`), chiến lược ổn định số học, atomic checkpointing và bảng siêu tham số theo từng quy mô.  
**Liên kết liên quan:** [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md) · [CLOUD_INFRASTRUCTURE.md](../training/CLOUD_INFRASTRUCTURE.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](../overview/PHOGPT_REFERENCE_AND_LEARNINGS.md)

---

## 1. Mục tiêu Causal Language Modeling (CLM) & Cách dịch chuyển Input/Target

Mô hình ngôn ngữ sinh (Decoder-only) học phân phối xác suất chuỗi token theo quy tắc dây chuyền (chain rule):
$$P(t_0, t_1, \dots, t_{S}) = \prod_{k=0}^{S-1} P(t_{k+1} \mid t_0, \dots, t_k)$$

### Phép dịch chuyển 1 vị trí (Next-Token Shift)
Từ một lát cắt liên tục độ dài `S + 1` tokens lấy từ file binary `.bin`: `chunk = tokens[offset .. offset + S + 1]`:
- **Input (`x`):** `chunk[0 .. S]` (từ vị trí `0` đến `S - 1`).
- **Target (`y`):** `chunk[1 .. S + 1]` (dịch sang phải 1 vị trí, từ `1` đến `S`).

Tại mỗi bước vị trí $k \in \{0, \dots, S-1\}$, mô hình chỉ được phép nhìn thấy tiền tố `x[0..=k]` (nhờ Causal Mask) và bị phạt bằng Cross-Entropy nếu dự đoán sai `y[k] = x[k+1]`.

### Minh họa trực quan với Ví dụ Bắt buộc

Giả sử câu gốc sau khi tokenize có chuỗi 4 token (minh họa ở mức từ/âm tiết để dễ theo dõi; trong thực tế `tokenizers` ánh xạ thành `u16` IDs):

- Chuỗi đầy đủ (`S + 1 = 4` tokens): `["Tôi", "đang", "học", "Rust"]` $\rightarrow$ giả sử ID tương ứng là `[412, 88, 159, 5021]`.
- Cắt làm **Input (`x = chunk[0..3]`)**: `"Tôi đang học"` $\rightarrow$ `[412, 88, 159]`
- Cắt làm **Target (`y = chunk[1..4]`)**: `"đang học Rust"` $\rightarrow$ `[88, 159, 5021]`

| Vị trí $k$ | Ngữ cảnh đầu vào mà Causal Mask cho phép nhìn | Token đầu vào `x[k]` | Token mục tiêu `y[k]` cần dự đoán |
| :---: | :--- | :--- | :--- |
| `0` | `["Tôi"]` | `"Tôi"` (`412`) | `"đang"` (`88`) |
| `1` | `["Tôi", "đang"]` | `"đang"` (`88`) | `"học"` (`159`) |
| `2` | `["Tôi", "đang", "học"]` | `"học"` (`159`) | **`"Rust"` (`5021`)** |

*Lưu ý quan trọng:* Nếu `x` dài `S = 512`, một lần chạy forward duy nhất tính đồng thời cả `512` bài toán dự đoán token tiếp theo — không cần chạy vòng lặp từng từ khi training.

---

## 2. Sơ đồ Luồng Vòng lặp Training (12 Thành phần)

```mermaid
flowchart TD
    D1["1. Mmap Dataset Loader (train.bin, coprime stride)"] --> D2["2. Batch Generator (x, y: [B_micro, S])"]
    D2 --> F3["3. Model Forward (Burn 0.22)"]
    M4["4. Causal Attention Mask (upper-tri -inf)"] --> F3
    F3 --> L5["5. FP32 Cross-Entropy Loss (logits vs y)"]
    L5 --> B6["6. Backprop (loss / GA -> .backward())"]
    B6 --> GA10["10. GradientsAccumulator (tích lũy GA micro-steps)"]
    GA10 -- "Chưa đủ GA bước" --> D2
    GA10 -- "Đủ GA bước" --> GC9["9. Global L2 Norm Clip (1.0) + Non-Finite Guard"]
    GC9 -- "Phát hiện NaN/Inf" --> SKIP["Bỏ qua bước (zero_grad), ghi log cảnh báo"]
    GC9 -- "Hợp lệ" --> LR8["8. Warmup + Cosine LR Scheduler"]
    LR8 --> OPT7["7. AdamW Optimizer Step"]
    OPT7 --> VAL12["12. Validation Loop (mỗi eval_interval)"]
    VAL12 --> CK11["11. Atomic Checkpoint Manager (mỗi save_interval / timeout)"]
```

---

## 3. Thiết kế Chi tiết 12 Thành phần Training Pipeline

### 1) Dataset Loader (`src/data.rs`)
- Dùng `memmap2::MmapOptions` ánh xạ trực tiếp file `train.bin` (`u16` token IDs) vào không gian địa chỉ ảo — tiêu tốn gần như **0 MB RAM** lúc khởi động, hệ điều hành tự tải các trang nhớ cần thiết.
- Kế thừa kỹ thuật **Coprime-Stride Shuffling** từ `Meiiie-LLM`: tính tổng số block $M = \lfloor (N_{\text{tokens}} - 1) / S \rfloor$. Chọn bước nhảy $\text{stride} \approx \lfloor 0.618033 \cdot M \rfloor \mid 1$ và tăng dần theo bước `2` cho tới khi $\gcd(\text{stride}, M) = 1$. Khi truy vấn bước toàn cục `g_idx`, chỉ số block là `(g_idx * stride) % M`. Đảm bảo duyệt toàn bộ corpus không trùng lặp, thứ tự tất định 100% khi resume từ `step`.

### 2) Batch Generator (`src/data.rs`)
- Gom `B_micro` block kích thước `S + 1`, tách thành `x: [B_micro, S]` và `y: [B_micro, S]` (chỉ có 1 phép `memcpy` liên tục từ mmap vào buffer CPU rồi chuyển sang `Device::cuda(0)`).
- Áp dụng **Document Packing**: các văn bản ngắn nối liên tiếp trong `train.bin` ngăn cách bởi token `<|endoftext|>`. *(Trong v1 Ponytail, không tạo explicit $O(S^2)$ cross-document mask để tránh tốn gấp đôi VRAM attention; `<|endoftext|>` đủ làm tín hiệu ngắt ngữ cảnh cho Pretraining).*

### 3) Model Forward (`src/model.rs`)
- Thực thi tuần tự: `tok_emb(x)` $\rightarrow$ `L` khối `TransformerBlock` (Pre-RMSNorm $\rightarrow$ RoPE + Causal MHA $\rightarrow$ Residual $\rightarrow$ Pre-RMSNorm $\rightarrow$ SwiGLU $\rightarrow$ Residual) $\rightarrow$ `final_norm` $\rightarrow$ Tied LM Head chiếu sang `[B_micro, S, V]`.

### 4) Causal Attention Mask (`src/model.rs`)
- Tạo 1 lần trên device ma trận tam giác trên kích thước `[1, 1, max_seq_len, max_seq_len]` với phần tử `j > i` mang giá trị `-1e9` (hoặc `f32::NEG_INFINITY`), phần tử `j <= i` bằng `0.0`. Khi chạy forward với độ dài thực tế `seq_len`, cắt slice `[0..seq_len, 0..seq_len]` cộng thẳng vào attention logits `Q K^T / sqrt(d_k)` trước `softmax`.

### 5) Cross-Entropy Loss (`src/train.rs`)
- Duỗi logits từ `[B_micro, S, V]` thành `[B_micro * S, V]` và targets thành `[B_micro * S]`.
- Ép kiểu logits sang **`f32`** (nếu đang chạy AMP) trước khi tính `log_softmax` và Negative Log-Likelihood (`CrossEntropyLoss`) để tránh tràn/hụt số học trên hàm mũ $e^{z_i}$.
- Không dùng label smoothing ở pretraining (`smoothing = 0.0`) để Perplexity phản ánh đúng phân phối thật.

### 6) Backpropagation (`src/train.rs`)
- Với mỗi micro-batch $m \in \{1, \dots, \text{GA}\}$: chia loss cho `grad_accum` (`scaled_loss = loss / (grad_accum as f32)`) **trước** khi gọi `scaled_loss.backward()`. Việc chia trước đảm bảo tổng gradient tích lũy bằng đúng trung bình cộng trên toàn bộ Effective Batch, giúp Learning Rate không bị phụ thuộc vào `grad_accum`.

### 7) AdamW Optimizer (`src/optim.rs`)
- Dùng `burn::optim::AdamWConfig` với **Decoupled Weight Decay**:
  - $\beta_1 = 0.9$, $\beta_2 = 0.95$ (chuẩn LLM ổn định hơn `0.999` mặc định), $\epsilon = 10^{-8}$, `weight_decay = 0.1`.
  - **Nhóm tham số không áp dụng Weight Decay (`wd = 0.0`):** các vector 1D `RMSNorm` (`gamma`) và `Token Embedding` (đặc biệt quan trọng khi dùng Weight Tying). *(`// ponytail: verify parameter-group WD exclusion in Burn 0.22; if Burn AdamWConfig applies uniform WD at first, keep wd=0.05 globally in M2 and split param groups in M3`).*

### 8) Learning Rate Scheduler (`src/optim.rs`)
- Kết hợp **Linear Warmup** (tăng tuyến tính từ `0` lên `peak_lr` trong `5%` số bước đầu, tối thiểu `200`–`500` bước) + **Cosine Annealing Decay** (giảm theo đường cong cosin xuống `min_lr = 0.1 * peak_lr` tại `max_steps`, dùng `CosineAnnealingLrSchedulerConfig` của Burn kết hợp warmup wrapper).

### 9) Gradient Clipping & Pre-step Non-finite Guard (`src/optim.rs`)
- Sau khi tích lũy đủ `GA` micro-steps, tính **Global L2 Gradient Norm**:
  $$\|g\|_2 = \sqrt{\sum_{p \in \Theta} \|g_p\|_2^2}$$
- **Pre-step Guard (học từ `Meiiie/optim.py`):** Kiểm tra `loss.is_finite()` và `global_norm.is_finite()`. Nếu có bất kỳ `NaN` hay `Inf` nào, **hủy bước cập nhật** (`zero_grad`), ghi log cảnh báo và tuyệt đối không cho `optimizer.step()` làm hỏng momentum $m, v$.
- Nếu hữu hạn, dùng `GradientClippingConfig::Norm(1.0)` cắt tỷ lệ mọi gradient khi $\|g\|_2 > 1.0$.

### 10) Gradient Accumulation (`src/train.rs`)
- Dùng `burn::optim::GradientsAccumulator` để tích lũy gradient qua `GA` lần `.backward()` liên tiếp trước một lần `optimizer.step()`. Cho phép đạt Effective Batch Size chuẩn (`65,536`–`131,072` tokens/step) trong giới hạn `16 GiB` VRAM của Kaggle T4.

### 11) Atomic Checkpoint Manager (`src/checkpoint.rs`)
Lưu định kỳ mỗi `save_interval` bước VÀ ngay khi chạm ngưỡng `--max-wall-hours 10.5`:
- **Trạng thái lưu đầy đủ để Resume 100% tất định:**
  1. `model.mpk` (`burnpack` hoặc `safetensors` trọng số model).
  2. `optim.mpk` (trạng thái $m, v$ và step của AdamW).
  3. `meta.json` (`global_step`, `tokens_seen`, `best_val_loss`, `lr_scheduler_step`, `rng_seed_state`, `data_cursor_idx`, bản sao `config.toml`, `git_commit`).
- **Quy trình Atomic Write:** Ghi toàn bộ vào thư mục `ckpt_step_005000.tmp/`, `fsync`, rồi mới `std::fs::rename` sang `ckpt_step_005000/` và cập nhật symlink/file `LATEST`. Nếu phiên Kaggle bị ngắt giữa lúc đang ghi, bản `LATEST` cũ vẫn nguyên vẹn 100%.

### 12) Validation Loop (`src/eval.rs`)
- Mỗi `eval_interval` bước (ví dụ 250–500 bước), chuyển model sang chế độ không tạo đồ thị autograd, duyệt cố định `N_eval_batches` (ví dụ `64` batches) trên `val.bin` (không bao giờ trộn vào `train.bin`).
- Tính `val_loss`, `perplexity = exp(val_loss)`, `BPC`, `BPB`, và chạy sinh thử 3–5 prompt tiếng Việt cố định ghi vào log để mắt người kiểm tra trực tiếp chất lượng câu chữ.

---

## 4. Bảng Siêu tham số Khởi đầu theo Từng Quy mô Model

| Tham số | `1M` (Debug CPU) | `10M` (Micro Val) | `50M` (Starter ⭐) | `100M` (Base Scale) | `350M` (Tham khảo) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vocab_size` ($V$) | `4,096` | `16,384` | `16,384` | `16,384` | `32,768` |
| `max_seq_len` ($S$) | `256` | `512` | `512` | `1,024` | `1,024` |
| `micro_batch` ($B$) | `32` | `16` | `8` *(hoặc 12)* | `4` | `1` |
| `grad_accum` ($\text{GA}$) | `2` | `4` | `16` *(hoặc 11)* | `32` | `128` |
| **Tokens / Step** | `16,384` | `32,768` | `65,536` | `131,072` | `131,072` |
| **Total Steps** ($20N$) | `1,332` | `6,483` | `15,044` | `14,883` | `52,168` |
| `peak_lr` (AdamW) | `1.0e-3` | `6.0e-4` | `4.0e-4` | `3.0e-4` | `3.0e-4` |
| `min_lr` (10% peak) | `1.0e-4` | `6.0e-5` | `4.0e-5` | `3.0e-5` | `3.0e-5` |
| `warmup_steps` | `100` | `300` | `500` | `500` | `1,000` |
| `weight_decay` | `0.1` | `0.1` | `0.1` | `0.1` | `0.1` |
| `grad_clip_norm` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| **Precision (Kaggle T4)** | `FP32` | `FP32` | `FP32` | `FP32` *(chậm)* | Không khả thi |
| **Precision (RTX 4090+)** | `FP32` | `BF16` | `BF16` | `BF16` | `BF16` |

### Chính sách Precision Trung thực
- **Trên Kaggle T4 (`sm_75`):** Luôn khởi đầu bằng **FP32 thuần** vì `burn` chưa có `GradScaler` tự động kiểu PyTorch và T4 không có `BF16` Tensor Core. Ở mốc `50M`, FP32 chỉ tốn `5.81 GiB / 16 GiB` VRAM nên vừa rất an toàn vừa loại bỏ hoàn toàn rủi ro `NaN` do underflow `f16`.
- **Nếu mở rộng sang FP16 trên T4 ở Phase 2:** Phải tự cài `DynamicLossScaler` (nhân loss lên $2^{15}$, kiểm tra overflow sau khi unscale gradient trước khi clip & step AdamW) và vượt qua bài test hội tụ 1,000 bước không mất ổn định trước khi dùng cho run dài.
- **Trên RTX 3090 / L4 / RTX 4090 / A100 (`sm_80+`):** Dùng **BF16** (có dải số mũ 8-bit y hệt FP32) + master weights/AdamW FP32 — không cần `GradScaler`, tăng tốc 3–4× so với FP32.

> [!NOTE]
> **Bài học Chinchilla & Multi-Epoch từ `PhoGPT-7B5` $\rightarrow$ `PhoGPT-4B`:**  
> Thực nghiệm của VinAI cho thấy `PhoGPT-4B` (`3.7B` params, học `102B` tokens qua **`2 epochs`** trên `482 GB` = **`~27.6 tokens/param`**) vượt trội toàn diện so với `PhoGPT-7B5` (`7.5B` params nhưng chỉ có `41 GB` data). Vì vậy, `River Long` ưu tiên huấn luyện đủ sâu ($\ge 20N$ tokens) thay vì tăng cỡ model sớm; ở M5 (`50M`, `985.92M` tokens), việc lặp lại **`~1.5–2 epochs`** trên bộ dữ liệu 9 nhóm sạch (~3 GB của M4) hoàn toàn an toàn và hiệu quả.
