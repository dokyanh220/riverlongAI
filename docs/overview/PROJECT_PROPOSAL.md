# PROJECT PROPOSAL: River Long — Vietnamese LLM from Scratch in Rust

**Tài liệu số:** 01 · **Phạm vi:** Tổng quan dự án, mục tiêu nghiên cứu, phạm vi khả thi và 7 kết luận định hướng.  
**Liên kết nhanh:** [MEIIIE_COMPARISON_AND_METHODOLOGY.md](../overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [TECHNICAL_ARCHITECTURE.md](../architecture/TECHNICAL_ARCHITECTURE.md) · [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md) · [ROADMAP.md](../overview/ROADMAP.md)

---

## 1. Bối cảnh và Ý tưởng Dự án

**River Long** là dự án nghiên cứu và học tập nhằm tự xây dựng một mô hình ngôn ngữ tiếng Việt (**Vietnamese Decoder-Only Language Model**) được huấn luyện **hoàn toàn từ đầu (Training from Scratch)** bằng ngôn ngữ **Rust**.

Dự án đặt trọng tâm vào việc hiểu sâu bản chất toán học và hệ thống đằng sau một LLM — từ bước làm sạch dữ liệu tiếng Việt, huấn luyện tokenizer, cài đặt Transformer forward/backward, vòng lặp tối ưu hóa, quản lý bộ nhớ GPU (VRAM) cho đến chương trình suy luận (inference) độc lập — thay vì chỉ gọi API hay tinh chỉnh (fine-tune) trọng số có sẵn từ Python.

### Các yêu cầu bắt buộc của dự án
- **Ngôn ngữ cài đặt cốt lõi:** 100% **Rust** cho toàn bộ pipeline tiền xử lý/đóng gói dữ liệu, định nghĩa kiến trúc model, forward pass, backpropagation, optimizer, training loop, checkpointing và inference.
- **Không sử dụng Python/PyTorch trong đường dẫn huấn luyện hoặc suy luận:** Python tuyệt đối không được tham gia vào forward, backward, optimizer hay training loop. Nếu cần vẽ biểu đồ hoặc kiểm tra thống kê ngoại tuyến, Python chỉ đóng vai trò công cụ phụ trợ tách biệt hoàn toàn.
- **Ngôn ngữ mô hình:** Tiếng Việt (ưu tiên dữ liệu mở, sạch, chuẩn Unicode NFC).
- **Khởi tạo từ số 0:** Không nạp bất kỳ pretrained weights nào; mọi tham số được khởi tạo ngẫu nhiên theo phân phối chuẩn $\mathcal{N}(0, 0.02)$ (kèm scaled output projections $1/\sqrt{2L}$).
- **Chạy trên Cloud GPU giá rẻ / miễn phí:** Ưu tiên **Kaggle GPU T4 miễn phí** để bắt đầu, có khả năng lưu và khôi phục checkpoint an toàn khi phiên cloud bị ngắt.
- **Kiến trúc Config-Driven dễ mở rộng:** Mở rộng từ `1M` $\rightarrow$ `10M` $\rightarrow$ `50M` $\rightarrow$ `100M` $\rightarrow$ `350M` bằng thay đổi file cấu hình TOML, không phải viết lại code kiến trúc.
- **Chương trình inference độc lập:** Tách riêng binary suy luận chỉ nạp trọng số đã huấn luyện và tokenizer, không kéo theo dependency huấn luyện.

---

## 2. Định vị Học thuật: Không nhầm lẫn Loss, Parameters và Trí tuệ

Đây là dự án **nghiên cứu và rèn luyện kỹ năng AI Systems + Rust**, **không đặt mục tiêu cạnh tranh với các LLM thương mại** (như Qwen, Llama, Gemini hay GPT). Để đánh giá trung thực tiến độ, dự án quán triệt 3 nguyên tắc nhận thức:

1. **Giảm Training Loss $\neq$ Hiểu ngôn ngữ thực sự:** Loss giảm chỉ chứng minh mô hình tối ưu hóa tốt phân phối xác suất token tiếp theo trên tập dữ liệu quan sát được. Thực nghiệm từ dự án tham chiếu `Meiiie-LLM` cho thấy khi tăng cường thêm 2.0 tỷ token web/PDF sạch giúp `eval_ce` giảm đều (`2.4610 -> 2.3803`), điểm trả lời câu hỏi nhân quả đời sống vẫn chỉ đạt `3/50 (6.0%)` vì mật độ tri thức khoa học trong báo chí web quá thấp.
2. **Số Parameters $\neq$ Chất lượng mô hình:** Một mô hình `50M` tham số được huấn luyện đủ token (`~1B` tokens) trên dữ liệu tiếng Việt giàu tri thức (Wikipedia, Wikibooks, bài giải thích) sẽ cho câu văn đúng ngữ pháp và mạch lạc hơn nhiều so với một mô hình `350M` bị thiếu dữ liệu (undertrained) hoặc nạp toàn rác web/SEO.
3. **Giới hạn tự nhiên của mô hình nhỏ (`10M`–`50M`):** Ở ngưỡng 10M–50M tham số, mô hình đủ khả năng học cấu trúc âm tiết tiếng Việt có dấu, ngữ pháp câu đơn/câu ghép, hoàn thành văn bản tự nhiên và văn phong cơ bản; **không kỳ vọng** khả năng ghi nhớ bách khoa toàn thư chính xác, suy luận toán nhiều bước hay không bị ảo giác (hallucination).

---

## 3. Phạm vi Dự án (In-Scope vs Out-of-Scope)

### Trong phạm vi (In-Scope — Phiên bản v1)
- Xây dựng codebase **1 Cargo crate (`riverlong`) với 10 module tách biệt rõ ràng** và 2 binary (`riverlong` cho data/train/eval/bench, `riverlong-infer` cho inference độc lập).
- Pipeline xử lý dữ liệu tiếng Việt thuần Rust (NFC, lọc rác, dedup SHA-256, chia tập train/val/test theo document trước dedup, tokenizer Byte-Level BPE `16,384`, xuất binary shard mmap).
- Kiến trúc Decoder-Only Transformer chuẩn hóa tối giản: Pre-RMSNorm, RoPE, Causal Multi-Head Attention, SwiGLU, Residual Connections, Weight Tying.
- Vòng lặp huấn luyện Causal Language Modeling bằng **Burn `0.22.1`** (`burn-cuda` cho GPU, `burn-flex` cho CPU): AdamW, Warmup + Cosine Decay, Gradient Accumulation, Global Norm Clipping, Pre-step Non-finite Guard, Atomic Checkpointing.
- Bộ kiểm thử kỹ thuật và đánh giá ngôn ngữ tiếng Việt (Overfit 1 batch, Gradient check, Checkpoint recovery determinism, `BPC`/`BPB`, Perplexity, Probe generation & kiểm tra lặp token).

### Ngoài phạm vi / Không khả thi ở ngân sách hiện tại (Out-of-Scope)
- Huấn luyện mô hình **`350M` (`341.89M` params)** trên Kaggle T4 miễn phí (cần ~1,577 giờ FP32 hoặc ~344 giờ FP16 — bất khả thi với quota 30h/tuần).
- Tự viết custom CUDA/PTX kernel (như FlashAttention backward) hoặc các block phức tạp năm 2026 (`Engram`, `BlockAttnRes`, `Canon-4`, `NorMuon`, `SmearGate`) ngay ở v1.
- Context length dài ($\ge 4{,}096$) không có FlashAttention backward (bùng nổ VRAM $O(S^2)$).
- Post-training SFT đa lượt, DPO/RLHF/RLVR, hay đa phương thức (vision/audio) trước khi base model 50M hội tụ ổn định.
- Xây dựng Web Chat UI, API server `tokio` hay lưu trữ dữ liệu quy mô 30TB như các hệ thống production.

---

## 4. Tổng kết 7 Quyết định Định hướng (Executive Summary)

### 4.1. Cấu hình Model được đề xuất (Lộ trình 2 bước)
Áp dụng chiến lược **Validate nhỏ trước, Scale vừa sau** với cùng một tokenizer `V = 16,384` (tái sử dụng 100% dataset đã tokenize):

| Vai trò | Quy mô | Kiến trúc ($L \times d \times h$, $d_{ff}$, $S$) | Exact Params (Tied) | Tokens mục tiêu ($20N$) | Peak VRAM (FP32 / AMP) | Thời gian T4 FP32 | Thời gian RTX 4090 BF16 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Giai đoạn 1: Kiểm chứng Pipeline** | **10M (Micro)** | $8 \times 256 \times 4$, $d_{ff}=704$, $S=512$ | **`10,621,184`** | `212.42M` | `4.55` / `3.47 GiB` | **~2.2–3.7 giờ** | ~0.10–0.15 giờ |
| **Giai đoạn 2: Starter Flagship ⭐** | **50M (Small)** | $12 \times 512 \times 8$, $d_{ff}=1{,}536$, $S=512$ | **`49,295,872`** | `985.92M` (~1B) | `5.81` / `4.21 GiB` | **~32.2–37.6 giờ** | **~1.85–2.2 giờ** |

*(Cấu hình `1M` [`1,090,432` params] dùng làm unit/smoke test CPU; `100M` [`97,536,768` params] là mục tiêu nâng cấp tùy chọn trên RTX 4090; `350M` [`341,885,952` params] chỉ mang tính tham khảo lý thuyết vì vượt ngân sách — xem chi tiết tại [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md)).*

### 4.2. Framework Rust được lựa chọn
- **Framework chính:** **Burn `v0.22.1`** (`burn-cuda` qua CubeCL cho NVIDIA GPU + `burn-flex` thuần Rust cho CPU).
- **Lý do kỹ thuật:** Hỗ trợ trọn vẹn autograd, training from scratch, `AdamW`, `GradientsAccumulator`, `GradientClippingConfig`, `CosineAnnealingLrScheduler`, `RmsNorm`, `RotaryEncoding`, checkpointing (`burnpack`/`safetensors`) và API không còn generic `<B: Backend>` giúp tốc độ biên dịch nhanh gấp ~14.7× khi lặp thiết kế model.
- **Loại bỏ:** `tch-rs` (`0.26.x`) vì bọc C++ `libtorch`/PyTorch; `candle` (`0.11.1`) vì tối ưu cho inference và thiếu nhiều primitive training (gradient accumulation, grad clipping, scheduler, checkpoint optimizer state); `ndarray` (`0.17.2`) và `tokio` (`1.54.1`) theo kỷ luật YAGNI.
- **Crate phụ trợ:** `tokenizers` (`1.0.0`), `rayon` (`1.12.0`), `serde` (`1.0.229`), `tracing` (`0.1.x`), `unicode-normalization`, `memmap2`, `sha2`, `rand_chacha`, `thiserror`, `anyhow`, `clap`.
- **Chi tiết minh bạch:** Burn chưa có `GradScaler` tự động kiểu PyTorch AMP và T4 (`sm_75`) không có BF16 Tensor Core $\rightarrow$ dùng **FP32 baseline trên Kaggle T4** để đảm bảo 100% ổn định số học (hoặc dùng BF16 gốc khi thuê GPU RTX 3090/4090/L4/A100).

### 4.3. Chiến lược Dataset Tiếng Việt (`DATASET_STRATEGY.md`)
- **Nguồn dữ liệu giấy phép mở:** Kết hợp **Vietnamese Wikipedia & Wikibooks** (CC BY-SA), **FineWeb-2 `vie_Latn`** (ODC-By 1.0), **HPLT `vi`** (CC0 1.0) và **OpenAssistant OASST1 Vi** (Apache 2.0). Cảnh báo rõ bản quyền Non-Commercial với `UIT-ViQuAD` (CC BY-NC) và rủi ro bản quyền báo chí với `binhvq` news.
- **Bài học cốt lõi từ `Meiiie-LLM`:** Không nạp thuần báo chí web loãng tri thức; giữ tỷ trọng **kiến thức bách khoa/giải thích (Wikipedia + Wikibooks + STEM) ở mức 25–30%** thay vì 4%, lọc mạnh spam nhà cái/webnovel convert Trung Quốc/lỗi OCR.
- **Pipeline 8 bước chống Data Leakage:** Chuẩn hóa **Unicode NFC** $\rightarrow$ làm sạch văn bản $\rightarrow$ **chia Train/Val/Test bằng SHA-256 ở cấp Document trước khi dedup** $\rightarrow$ khử trùng lặp chính xác $\rightarrow$ lọc chất lượng $\rightarrow$ tokenize bằng **Byte-Level BPE `V=16,384`** $\rightarrow$ đóng gói thành **Binary Shard (`u16` + header + `DATA_LEDGER.json`)** trên CPU trước khi đưa lên GPU.

### 4.4. Hạ tầng Cloud Infrastructure (`CLOUD_INFRASTRUCTURE.md`)
- **Môi trường khởi đầu:** **Kaggle Notebooks GPU T4 ×2 miễn phí** (16 GiB VRAM/card, `sm_75`, 30h/tuần, tối đa 12h/phiên, ~30 GB RAM, 4 vCPU, 20 GB `/kaggle/working`, CUDA 12.x).
- **Quy trình vận hành:** Chung một codebase Cargo giữa máy local (`burn-flex` CPU) và Kaggle (`burn-cuda` GPU); cache `~/.cargo` và `target/` để không biên dịch lại mỗi phiên; mount binary shard qua Kaggle Input Dataset (read-only); tự động dừng an toàn tại mốc `10.5` giờ (`--max-wall-hours`), lưu checkpoint atomic (`.tmp` + `rename`) và khôi phục bằng `--resume`.
- **Lộ trình nâng cấp giá rẻ:** Khi cần tốc độ cao và BF16 gốc, chuyển sang **Vast.ai / RunPod** (RTX 3090 `~\$0.21/h` hoặc RTX 4090 `~\$0.47/h`).

### 4.5. Tổng Chi phí Dự kiến

| Kịch bản triển khai | Phạm vi hoàn thành | Tài nguyên sử dụng | Chi phí GPU | Chi phí lưu trữ | Tổng chi phí ước tính |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Phương án A: 100% Miễn phí** | `1M` (local) + `10M` (~3h) + `50M` (~35h trong 2 tuần) | Local CPU + Kaggle Free T4 (30h/tuần) | **\$0** | **\$0** (Kaggle Datasets / HF Private) | **\$0 USD** |
| **Phương án B: Ngân sách siêu nhỏ (Khuyên dùng nếu muốn nhanh)** | `1M` (local) + `10M` (Kaggle T4, \$0) + `50M` (~2.2h trên RTX 4090) | Kaggle T4 + Vast.ai/RunPod RTX 4090 (`~\$0.47–\$0.70/h`) | **\$1.50 – \$3.00** *(gồm thời gian setup/debug)* | **\$0** | **~\$2 – \$5 USD** |
| **Phương án C: Mở rộng `100M` (Tùy chọn sau Milestone 5)** | Toàn bộ Phương án B + `100M` (~1.95B tokens, ~8h trên RTX 4090) | Vast.ai/RunPod RTX 4090 BF16 | **\$4.00 – \$7.00** | **\$0 – \$1** | **~\$6 – \$12 USD** |

*(Lưu ý: Mốc `350M` cần ~41 giờ A100 hoặc ~90 giờ RTX 4090 $\rightarrow$ chi phí **\$45–\$90+ USD**, nằm ngoài ngân sách khởi đầu).*

### 4.6. Roadmap Triển khai theo 7 Milestones (`ROADMAP.md`)
1. **M0 — Môi trường & Burn CUDA Smoke Test:** Cài Rust + xác minh `burn-cuda` trên Kaggle T4 (`sm_75`) & benchmark FP32 vs CPU `burn-flex`.
2. **M1 — Pipeline Dữ liệu Tiếng Việt & Tokenizer `16K`:** Chuẩn hóa NFC, lọc rác, chia tập 0-leak, đóng gói shard binary và audit *Truyện Kiều*.
3. **M2 — Lõi Transformer & Kiểm thử Toán học:** Code kiến trúc Decoder-only, kiểm tra gradient sai phân hữu hạn và overfit 1 micro-batch (`loss < 0.05`).
4. **M3 — Training Loop & Atomic Checkpointing:** Mmap loader bước nhảy nguyên tố cùng nhau, AdamW, Warmup+Cosine, GradAccum, Clipping, test dừng & resume trùng khớp $< 10^{-5}$.
5. **M4 — Validation Run `10M` trên Kaggle T4 (\$0):** Train đủ `212M` tokens (~2.2–3.7h), kiểm chứng đường cong hội tụ và sinh văn bản tiếng Việt cơ bản.
6. **M5 — Flagship Run `50M` & Đánh giá Toàn diện:** Train ~`1B` tokens (Kaggle T4 ~35h hoặc RTX 4090 ~2.2h), chạy đủ 7 bài test đánh giá ngôn ngữ.
7. **M6 — Standalone Inference CLI & Scale-Up `100M`:** Đóng gói binary `riverlong-infer` có KV-cache, tách biệt khỏi dependency training; tùy chọn scale lên `100M` bằng file config TOML.

### 4.7. Kiến thức cần nắm trước mỗi Milestone (Tóm tắt)
- **Trước M0:** Cargo workspace/features, Rust ownership cơ bản, CUDA toolkit / compute capability (`sm_75`), Burn `0.22` runtime `Device`.
- **Trước M1:** UTF-8 vs Unicode NFC/NFD với dấu tiếng Việt, thuật toán Byte-Level BPE, memory-mapped I/O (`mmap`), xác suất rò rỉ dữ liệu (data leakage).
- **Trước M2:** Đại số tuyến tính tensor 4D (`[B, h, S, d_k]`), công thức RoPE, Causal Masking, SwiGLU, Pre-RMSNorm, Weight Tying và phép tính đạo hàm ngược (autograd tape).
- **Trước M3:** Phân biệt `micro_batch` vs `grad_accum`, AdamW decoupled weight decay, Warmup + Cosine Annealing, Global L2 Norm Clipping, nguyên lý atomic file write trên Linux.
- **Trước M4–M5:** Đọc biểu đồ Loss vs Gradient Norm, tính MFU (Model Flops Utilization), phân biệt Perplexity vs `BPC`/`BPB`, nhận diện hiện tượng lặp token (degeneration) và thiếu mật độ tri thức.
- **Trước M6:** Cơ chế KV-Cache trong autoregressive decoding, Temperature / Top-p (Nucleus) / Repetition Penalty, tối ưu biên dịch `--release` trên CPU.
