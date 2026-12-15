# River Long — Pure-Rust Vietnamese LLM from Scratch

**River Long** là dự án nghiên cứu và học tập nhằm tự xây dựng, huấn luyện và suy luận (inference) một mô hình ngôn ngữ tiếng Việt theo kiến trúc Decoder-Only Transformer **hoàn toàn bằng Rust từ trọng số khởi tạo ngẫu nhiên (Training from Scratch)** — không sử dụng pretrained weights và không dùng Python/PyTorch trong forward, backward, optimizer hay training loop.

Bộ thiết kế này áp dụng kỷ luật **Ponytail (YAGNI)**: sử dụng framework **Burn `0.22.1`** (`burn-cuda` + `burn-flex`), cấu trúc **1 Cargo crate với 10 module tách biệt**, lộ trình 2 bước **10M (`10,621,184` params) $\rightarrow$ 50M (`49,295,872` params)** trên ngân sách **\$0 Kaggle GPU T4 Free (FP32 baseline)**, đồng thời đối chiếu trực tiếp với các dự án tham chiếu **`Meiiie-LLM`**, **`PhoGPT`** và **`Vietcuna`** để kế thừa các thực hành tốt nhất cho tiếng Việt (9 nhóm dữ liệu người viết thật ~3 GB) và cắt bỏ các hạng mục phức tạp không cần thiết ở giai đoạn đầu.

> [!NOTE]
> **Trạng thái hiện tại:** Đã hoàn thành **`M0`–`M4`** (`10M` trên Kaggle T4: `val_loss = 3.5562`, `BPB = 1.1444` — xem [EVAL_10M.md](./docs/evaluation/EVAL_10M.md)) và **`M6`** (`riverlong-infer` KV-cache đạt `238–291 tok/s` CPU), đang chuẩn bị dữ liệu ~5 GB & benchmark cho **M5 (`50M`)**.

---

## Mục lục Tài liệu (`docs/`)

Xem mục lục đầy đủ theo 5 thư mục chức năng tại [docs/README.md](./docs/README.md):

| Nhóm chức năng | Tài liệu | Nội dung trọng tâm |
| :--- | :--- | :--- |
| **Tổng quan (`overview/`)** | [PROJECT_PROPOSAL.md](./docs/overview/PROJECT_PROPOSAL.md) · [ROADMAP.md](./docs/overview/ROADMAP.md) · [MEIIIE_COMPARISON_AND_METHODOLOGY.md](./docs/overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](./docs/overview/PHOGPT_REFERENCE_AND_LEARNINGS.md) · [VIETCUNA_REFERENCE_AND_LEARNINGS.md](./docs/overview/VIETCUNA_REFERENCE_AND_LEARNINGS.md) · [RISKS_AND_TRADEOFFS.md](./docs/overview/RISKS_AND_TRADEOFFS.md) | Đề xuất dự án, lộ trình 7 Milestones (`M0`–`M6`), đối chiếu `Meiiie-LLM`, `PhoGPT` & `Vietcuna` theo `/ponytail`, rủi ro & đánh đổi. |
| **Kiến trúc (`architecture/`)** | [TECHNICAL_ARCHITECTURE.md](./docs/architecture/TECHNICAL_ARCHITECTURE.md) · [MODEL_DESIGN.md](./docs/architecture/MODEL_DESIGN.md) | Đánh giá 9 crate Rust (Burn `0.22.1`), cấu trúc 1 crate/10 module, toán học Transformer & bảng 5 cỡ (`1M`–`350M`). |
| **Dữ liệu (`data/`)** | [DATASET_STRATEGY.md](./docs/data/DATASET_STRATEGY.md) | 9 nhóm dữ liệu người viết thật (~3 GB), pipeline 8 bước thuần Rust (NFC, hash-first split, dedup, `.bin`) và Byte-Level BPE `16K`. |
| **Huấn luyện (`training/`)** | [TRAINING_STRATEGY.md](./docs/training/TRAINING_STRATEGY.md) · [CLOUD_INFRASTRUCTURE.md](./docs/training/CLOUD_INFRASTRUCTURE.md) | 12 thành phần training pipeline, CLM shift, AdamW, Atomic Checkpointing, vận hành Kaggle T4 Free & Vast.ai/RunPod. |
| **Đánh giá (`evaluation/`)** | [EVALUATION_PLAN.md](./docs/evaluation/EVALUATION_PLAN.md) · [EVAL_10M.md](./docs/evaluation/EVAL_10M.md) · [METRICS_GLOSSARY.md](./docs/evaluation/METRICS_GLOSSARY.md) | 7 bài kiểm thử định lượng & ngôn ngữ, báo cáo M4 (`10M`) và **từ điển giải thích `val_loss`, `PPL`, `BPB`, `BPC`, `grad_norm`, `MFU`...** |
| **Thực hành** | [scripts/README.md](./scripts/README.md) · [notebooks/README.md](./notebooks/README.md) | Script tải 9 nhóm dữ liệu người thật & Runbook chạy đa phiên trên Kaggle T4. |
