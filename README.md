# River Long — Pure-Rust Vietnamese LLM from Scratch

**River Long** là dự án nghiên cứu và học tập nhằm tự xây dựng, huấn luyện và suy luận (inference) một mô hình ngôn ngữ tiếng Việt theo kiến trúc Decoder-Only Transformer **hoàn toàn bằng Rust từ trọng số khởi tạo ngẫu nhiên (Training from Scratch)** — không sử dụng pretrained weights và không dùng Python/PyTorch trong forward, backward, optimizer hay training loop.

Bộ thiết kế này áp dụng kỷ luật **Ponytail (YAGNI)**: sử dụng framework **Burn `0.22.1`** (`burn-cuda` + `burn-flex`), cấu trúc **1 Cargo crate với 10 module tách biệt**, lộ trình 2 bước **10M (`10,621,184` params) $\rightarrow$ 50M (`49,295,872` params)** trên ngân sách **\$0 Kaggle GPU T4 Free (FP32 baseline)**, đồng thời đối chiếu trực tiếp với dự án tham chiếu `Meiiie-LLM` để kế thừa 8 thực hành tốt nhất cho tiếng Việt và cắt bỏ 6 hạng mục phức tạp không cần thiết ở giai đoạn đầu.

> [!NOTE]
> **Trạng thái hiện tại:** Đang ở giai đoạn hoàn thiện **Technical Proposal & Research Documentation** (chưa viết source code Rust, chưa tạo `Cargo.toml` hay trọng số model).

---

## Mục lục Tài liệu Nghiên cứu (`docs/`)

| STT | Tài liệu | Nội dung trọng tâm |
| :---: | :--- | :--- |
| 1 | [PROJECT_PROPOSAL.md](./docs/PROJECT_PROPOSAL.md) | Tổng quan dự án, mục tiêu học thuật, phạm vi In/Out-of-Scope, và 7 kết luận định hướng (Model, Rust Stack, Dataset, Cloud, Chi phí, Roadmap, Kiến thức tiên quyết). |
| 2 | [MEIIIE_COMPARISON_AND_METHODOLOGY.md](./docs/MEIIIE_COMPARISON_AND_METHODOLOGY.md) | Đối chiếu trực tiếp với `Meiiie-LLM`: 8 kỹ thuật thực chiến nên kế thừa, 6 hạng mục cần cắt bỏ theo `/ponytail` (YAGNI), và phương pháp phát triển từng lát cắt dọc (Vertical-Slice Loop). |
| 3 | [TECHNICAL_ARCHITECTURE.md](./docs/TECHNICAL_ARCHITECTURE.md) | Đánh giá 9 crate Rust (phiên bản thực tế 2026), lý do chọn Burn `0.22.1` (kèm các giới hạn trung thực), tách biệt Python phụ trợ, và Clean Architecture 10 module trong 1 crate. |
| 4 | [MODEL_DESIGN.md](./docs/MODEL_DESIGN.md) | Giải thích toán học 9 thành phần Decoder-Only Transformer (Pre-RMSNorm, RoPE, Causal MHA, SwiGLU, Weight Tying), công thức tính parameters chính xác, và bảng phân tích 5 quy mô (`1M`–`350M`). |
| 5 | [DATASET_STRATEGY.md](./docs/DATASET_STRATEGY.md) | Nguồn dữ liệu tiếng Việt có giấy phép mở theo 6 nhóm, pipeline 8 công đoạn thuần Rust, Byte-Level BPE `16K`, chuẩn hóa NFC, khử trùng lặp, chống data leakage và tỷ trọng tri thức `VN-Edu`. |
| 6 | [TRAINING_STRATEGY.md](./docs/TRAINING_STRATEGY.md) | Thiết kế 12 thành phần training pipeline, phép dịch chuyển input/target Causal LM (`"Tôi đang học"` $\rightarrow$ `"đang học Rust"`), AdamW, Gradient Accumulation, Atomic Checkpointing, và siêu tham số. |
| 7 | [CLOUD_INFRASTRUCTURE.md](./docs/CLOUD_INFRASTRUCTURE.md) | Vận hành thực tế trên Kaggle GPU T4 ×2 (30h/tuần, 12h/phiên, 20 GB disk), cài Rust + CUDA `sm_75`, cache Cargo, khôi phục phiên bị ngắt, chung 1 codebase local/cloud, và bảng giá Vast.ai/RunPod. |
| 8 | [EVALUATION_PLAN.md](./docs/EVALUATION_PLAN.md) | 7 chỉ số theo dõi training, 7 bài kiểm thử định lượng & ngôn ngữ (Overfit batch nhỏ, kiểm tra gradient, checkpoint determinism, BPC/BPB, probe tiếng Việt, lặp token & hallucination). |
| 9 | [ROADMAP.md](./docs/ROADMAP.md) | Lộ trình 7 Milestones (`M0`–`M6`) kèm Definition of Done, thời lượng, chi phí GPU, và danh sách kiến thức cần nắm trước mỗi milestone. |
| 10 | [RISKS_AND_TRADEOFFS.md](./docs/RISKS_AND_TRADEOFFS.md) | Ma trận rủi ro kỹ thuật/vận hành, bảng đánh đổi kiến trúc, và các tính năng **không khả thi** trên phần cứng và ngân sách hiện tại. |
