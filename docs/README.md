# Mục lục Tài liệu Kỹ thuật (`docs/`)

Tài liệu của **River Long** được tách theo **5 thư mục chức năng độc lập** (mỗi thư mục đảm nhận 1 công việc riêng trong vòng đời xây dựng LLM bằng Rust):

```text
docs/
├── overview/       # 1. Tổng quan, lộ trình, rủi ro & đối chiếu Meiiie / PhoGPT / Vietcuna
├── architecture/   # 2. Kiến trúc hệ thống Rust (Burn) & thiết kế Transformer
├── data/           # 3. Chiến lược dữ liệu tiếng Việt & Tokenizer BPE 16K
├── training/       # 4. Pipeline huấn luyện & vận hành Cloud GPU (Kaggle T4)
└── evaluation/     # 5. Kế hoạch đánh giá & từ điển giải thích thông số
```

---

## 1. Tổng quan & Định hướng (`overview/`)
| Tài liệu | Nội dung |
| :--- | :--- |
| [PROJECT_PROPOSAL.md](./overview/PROJECT_PROPOSAL.md) | Đề xuất dự án, phạm vi In/Out-of-Scope và 7 kết luận định hướng cốt lõi. |
| [ROADMAP.md](./overview/ROADMAP.md) | Lộ trình 7 Milestones (`M0`–`M6`), Definition of Done, chi phí GPU và kiến thức tiên quyết. |
| [MEIIIE_COMPARISON_AND_METHODOLOGY.md](./overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) | Đối chiếu `Meiiie-LLM` (gồm cập nhật 12/2026): phần kế thừa và phần cắt bỏ theo `/ponytail`. |
| [PHOGPT_REFERENCE_AND_LEARNINGS.md](./overview/PHOGPT_REFERENCE_AND_LEARNINGS.md) | Đối chiếu `PhoGPT-4B` (`VinAI`): bài học Chinchilla `41GB -> 482GB`, BPE `20K` và cân bằng dữ liệu. |
| [VIETCUNA_REFERENCE_AND_LEARNINGS.md](./overview/VIETCUNA_REFERENCE_AND_LEARNINGS.md) | Đối chiếu `Vietcuna` (`ViLM-AI`): bài học tránh vocab `250K` đa ngôn ngữ và SFT dịch máy (`OpenOrca-Viet`). |
| [RISKS_AND_TRADEOFFS.md](./overview/RISKS_AND_TRADEOFFS.md) | Ma trận rủi ro kỹ thuật/vận hành, bảng đánh đổi và giới hạn phần cứng. |

## 2. Kiến trúc Hệ thống & Mô hình (`architecture/`)
| Tài liệu | Nội dung |
| :--- | :--- |
| [TECHNICAL_ARCHITECTURE.md](./architecture/TECHNICAL_ARCHITECTURE.md) | Đánh giá 9 crate Rust, lý do chọn Burn `0.22.1`, và kiến trúc 1 crate / 10 module. |
| [MODEL_DESIGN.md](./architecture/MODEL_DESIGN.md) | Toán học 9 thành phần Decoder-Only Transformer, công thức tính params và bảng 5 cỡ (`1M`–`350M`). |

## 3. Dữ liệu & Tokenizer (`data/`)
| Tài liệu | Nội dung |
| :--- | :--- |
| [DATASET_STRATEGY.md](./data/DATASET_STRATEGY.md) | 9 nhóm dữ liệu người viết thật (~3 GB), pipeline 8 bước thuần Rust (NFC, hash-first split, dedup, `.bin`) và BPE `16K`. |

## 4. Huấn luyện & Hạ tầng Cloud (`training/`)
| Tài liệu | Nội dung |
| :--- | :--- |
| [TRAINING_STRATEGY.md](./training/TRAINING_STRATEGY.md) | 12 thành phần training loop, CLM 1-token shift, AdamW, Gradient Accumulation, Atomic Checkpointing. |
| [CLOUD_INFRASTRUCTURE.md](./training/CLOUD_INFRASTRUCTURE.md) | Vận hành Kaggle T4 Free (`sm_75`), cache Cargo, auto-resume và so sánh chi phí Vast.ai/RunPod. |

## 5. Đánh giá & Giải thích Thông số (`evaluation/`)
| Tài liệu | Nội dung |
| :--- | :--- |
| [EVALUATION_PLAN.md](./evaluation/EVALUATION_PLAN.md) | 7 chỉ số theo dõi và 7 bài kiểm thử định lượng & ngôn ngữ tiếng Việt. |
| [EVAL_10M.md](./evaluation/EVAL_10M.md) | **Báo cáo & Model Card M4 (`10M`):** `val_loss = 3.5562`, `BPB = 1.1444`, CPU `~270 tok/s`, phân tích giới hạn và chuẩn bị cho M5. |
| [METRICS_GLOSSARY.md](./evaluation/METRICS_GLOSSARY.md) | **Từ điển giải thích dễ hiểu:** `train_loss`, `val_loss`, `PPL`, `BPB`, `BPC`, `grad_norm`, `MFU`, `bytes_per_token`, thuật ngữ kiến trúc/benchmark (`Chinchilla`, `ALiBi`, `ViTruthfulQA`...) và bảng chẩn đoán nhanh. |

---

## Hướng dẫn Thực hành (ngoài `docs/`)
- **Tải dữ liệu 9 nhóm (Python tách biệt):** [scripts/README.md](../scripts/README.md)
- **Chạy huấn luyện đa phiên trên Kaggle:** [notebooks/README.md](../notebooks/README.md)
