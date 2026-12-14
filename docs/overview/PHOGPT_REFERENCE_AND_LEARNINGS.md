# Đối chiếu Mô hình Tham khảo `PhoGPT` (VinAI) & Bài học cho `River Long`

**Tài liệu số:** 11 · **Phạm vi:** Tổng hợp kiến trúc, quy mô dữ liệu và đánh giá trung thực của dòng mô hình thuần tiếng Việt `PhoGPT` (`VinAIResearch/PhoGPT`, giấy phép **BSD-3-Clause**), rút trích 4 bài học áp dụng ngay và các hạng mục cắt bỏ theo kỷ luật `/ponytail`.  
**Liên kết liên quan:** [MEIIIE_COMPARISON_AND_METHODOLOGY.md](./MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [VIETCUNA_REFERENCE_AND_LEARNINGS.md](./VIETCUNA_REFERENCE_AND_LEARNINGS.md) · [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md) · [EVALUATION_PLAN.md](../evaluation/EVALUATION_PLAN.md) · [METRICS_GLOSSARY.md](../evaluation/METRICS_GLOSSARY.md)

---

## 1. Tổng quan & Tiến hóa `PhoGPT-7B5` $\rightarrow$ `PhoGPT-4B` / `PhoGPT-4B-Chat`

VinAI phát hành hai thế hệ mô hình ngôn ngữ tiếng Việt **huấn luyện từ khởi tạo ngẫu nhiên (Training from Scratch)** theo giấy phép mở **BSD-3-Clause**:

| Thông số | `PhoGPT-7B5` (Thế hệ 1 — 12/2023) | **`PhoGPT-4B` / `PhoGPT-4B-Chat`** *(Thế hệ 2 — Khuyên dùng)* |
| :--- | :--- | :--- |
| **Tham số chính xác** | ~7.5B | **3.7B** (`n_layers = 32`, `d_model = 3072`, `n_heads = 24`) |
| **Kiến trúc lõi** | MPT (Decoder-Only Transformer) | **MPT** (`llm-foundry`): **ALiBi** + **FlashAttention** (Triton) |
| **Context length** | Ngắn hơn | **8,192 tokens** |
| **Tokenizer (`vocab_size`)** | Byte-Level BPE tiếng Việt (`20,480`) | **Byte-Level BPE tiếng Việt (`20,480`)** |
| **Dữ liệu Pretraining** | `41 GB` (`1 GB` Wiki + `40 GB` báo chí) | **`482 GB`** $\approx$ **`102B` tokens** (2 epochs) |
| **Dữ liệu Chat / SFT** | ~150K cặp instruction | **`70K` instructions + `290K` hội thoại đa lượt** |
| **Bộ nhớ thực thi (FP16)** | Nặng hơn đáng kể | **~7 GB VRAM** (nhẹ, dễ chạy thực tế) |

> [!IMPORTANT]
> **Bài học Chinchilla sống còn:** Dù `PhoGPT-4B` (`3.7B`) giảm một nửa tham số so với `PhoGPT-7B5` (`7.5B`), nó **vượt trội hoàn toàn** về độ trôi chảy, suy luận và kiến thức thực tế vì VinAI đã tăng dữ liệu pretraining lên hơn **10 lần** (`41 GB` $\rightarrow$ `482 GB`, đạt tỷ lệ **`~27.6 tokens/param`** qua `2 epochs`). `PhoGPT-7B5` trước đó bị *undertrained* nặng do thiếu token.

- **Prompt template của `PhoGPT-4B-Chat`:**
  ```text
  ### Câu hỏi: {instruction}
  ### Trả lời:
  ```

---

## 2. Thành phần Dữ liệu Pretraining (`482 GB`) & Đánh giá Trung thực

Cấu phần bộ corpus `482 GB` sạch đã deduplicate của `PhoGPT-4B`:
- **Web crawl tiếng Việt:** `mC4` subset (~336 GB) + `OSCAR-2301` subset (~88 GB)
- **Báo chí:** `binhvq` Vietnamese News (~40 GB)
- **Chuyên ngành bổ sung:** Văn bản **Pháp luật Việt Nam** (~12 GB) + **Sách** (~3 GB) + **Y tế** (~1.5 GB) + **Wikipedia VI** (~1 GB)

### Điểm mạnh & Giới hạn khi đối chiếu thực tế
- **Điểm mạnh:**
  - Bộ tokenizer `20,480` thuần Việt đạt mật độ nén **`5.15 bytes/token`** (đồng hạng #1 cùng `Meiiie Ngo 1.2`).
  - Văn phong tiếng Việt tự nhiên và kiến thức địa phương tốt: đạt **`News BPB = 0.569`**, **`Prose BPB = 0.782`**, **`Overall Unseen BPB = 0.592`**, **`Literary Soul = 83.3%`**, và thể hiện tốt trên **`ViTruthfulQA`** (199 câu hỏi kiểm chứng sự thật Việt Nam).
- **Giới hạn trung thực:**
  - Hơn **95%** dữ liệu (`464 / 482 GB`) vẫn là web crawl (`mC4` + `OSCAR`) và báo chí thời sự, tỷ trọng tài liệu STEM/giáo trình/suy luận thấp $\rightarrow$ trên bảng benchmark độc lập của `Meiiie-LLM`, **`VMLU` chỉ đạt `28.2%`**, **`Suite-28 = 4.2%`**, **`VIVID Idioms = 32.5%`**.

---

## 3. 4 Bài học Áp dụng cho `River Long` vs Hạng mục Cắt bỏ (`/ponytail`)

### A. Áp dụng ngay vào `River Long`
1. **Tỷ lệ Tokens/Params quan trọng hơn phình tham số:** Kiên định lộ trình **`10M` (`212.42M` tokens)** $\rightarrow$ **`50M` (`985.92M` tokens, ~1.5–2 epochs trên bộ 3 GB sạch)** thay vì ham mở rộng model khi chưa đủ dữ liệu.
2. **Xác nhận `vocab_size = 16,384` là điểm ngọt cho tiếng Việt:** `PhoGPT-4B` chỉ cần **`20,480`** tokens đã đạt trần mật độ `5.15 bytes/token`; mức `16,384` của `River Long` giữ được hiệu quả gom âm tiết Việt tương đương trong khi tiết kiệm mạnh tham số bảng Embedding cho model `10M–100M`.
3. **Đa dạng hóa 9 nhóm dữ liệu, tránh bẫy `>95%` web/báo chí:** Không dồn quá 90% dung lượng vào web crawl như `PhoGPT`/`mC4`; cân bằng **9 nhóm nguồn người viết thật** (tăng mạnh Khoa học, Giáo dục, Sách/Văn học, Công nghệ, Xã hội, Pháp luật giữ ~5% và Hội thoại thực tế).
4. **Đánh giá trung thực theo kiến thức địa phương & giới hạn năng lực:** Học cách xây bộ kiểm tra sự thật tiếng Việt kiểu `ViTruthfulQA` trong [EVALUATION_PLAN.md](../evaluation/EVALUATION_PLAN.md) và công bố thẳng giới hạn suy luận của model nhỏ.

### B. Cắt bỏ theo nguyên tắc `/ponytail` (YAGNI)
- **Không đổi kiến trúc sang `MPT` / `ALiBi` / `LayerNorm`:** Giữ nguyên **`Pre-RMSNorm + RoPE + SwiGLU + Weight Tying`** đã hiện đại và gọn hơn trên Burn `0.22.1`.
- **Không tự viết `FlashAttention` Triton ở v1:** Với context ngắn `S = 512..1,024`, Causal MHA chuẩn trên Burn chạy đủ nhanh và dễ kiểm chứng gradient 1-1.
- **Không làm SFT `360K` (`### Câu hỏi / ### Trả lời`) lúc này:** Chỉ tập trung hoàn thành Pretraining sạch ở `M4` (`10M`) và `M5` (`50M`).
