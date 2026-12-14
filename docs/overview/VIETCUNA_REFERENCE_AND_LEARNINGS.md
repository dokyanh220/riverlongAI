# Đối chiếu Mô hình Tham khảo `Vietcuna` (ViLM-AI) & Bài học cho `River Long`

**Tài liệu số:** 12 · **Phạm vi:** Phân tích bản chất `CPT + SFT` từ `BLOOMZ` của dòng mô hình `Vietcuna` (`vilm-ai/vietcuna`), đối chiếu 4 hệ quy chiếu tiếng Việt và 4 bài học tránh vết xe đổ cho `River Long` theo kỷ luật `/ponytail`.  
**Liên kết liên quan:** [MEIIIE_COMPARISON_AND_METHODOLOGY.md](./MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](./PHOGPT_REFERENCE_AND_LEARNINGS.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md) · [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md) · [METRICS_GLOSSARY.md](../evaluation/METRICS_GLOSSARY.md)

---

## 1. Bản chất & Thông số Kỹ thuật (`vietcuna-3b-v2`, `vietcuna-7b-v3`)

Khác với `PhoGPT` hay `Meiiie-LLM` (huấn luyện từ con số 0), **`Vietcuna`** (do nhóm **ViLM / ViLM-AI** phát hành năm 2023) là mô hình **CPT (Continued Pre-Training) + SFT** xây dựng trên trọng số có sẵn của **`BLOOMZ`** (`bigscience/bloomz-3b` và `bigscience/bloomz-7b1`):

- **Kiến trúc gốc (`BLOOM` / `BLOOMZ`):** Decoder-Only Transformer dùng **`ALiBi` + `LayerNorm` + `GELU`**.
- **Từ vựng đa ngôn ngữ (`vocab_size = 250,880`):** Giữ nguyên bộ tokenizer 46 ngôn ngữ của BigScience. Trên quy mô `3B`, riêng bảng Embedding đã tốn `250,880 × 2,560 ≈ 642M` tham số (**>21% tổng mô hình**) chỉ để gánh hàng chục ngôn ngữ không dùng tới.
- **Dữ liệu Continued Pre-Training (CPT):** Chỉ bổ sung khoảng **`~12 GB`** văn bản báo chí & web tiếng Việt lên nền trọng số `BLOOMZ`.
- **Dữ liệu Supervised Fine-Tuning (SFT):** Fine-tune trên **`~200K` cặp hỏi-đáp + `400K` mẫu hội thoại**, trong đó có các bộ dịch/tổng hợp từ nguồn AI tiếng Anh như **`vilm/OpenOrca-Viet`**.
- **Giấy phép:** Kế thừa **BigScience RAIL License** từ `BLOOMZ` (có các ràng buộc về phạm vi sử dụng, không thoáng bằng Apache 2.0 hay BSD-3-Clause).
- **Prompt Template (`v3`):**
  ```text
  Một cuộc trò chuyện giữa một người dùng tò mò và một trợ lý trí tuệ nhân tạo. Trợ lý đưa ra các câu trả lời hữu ích, chi tiết và lịch sự cho các câu hỏi của người dùng.

  ### Human: {human_message}

  ### Assistant:
  ```

> [!NOTE]
> Chính nhóm tác giả ViLM sau đó cũng rời bỏ nền tảng `BLOOMZ` để chuyển sang kiến trúc họ **LLaMA** (**`VinaLLaMA`**), cho thấy kiến trúc LLaMA (`Pre-RMSNorm + RoPE + SwiGLU`) vượt trội hơn về lâu dài.

---

## 2. Bảng Đối chiếu 4 Hệ quy chiếu Tiếng Việt

| Tiêu chí | `Vietcuna-7B-v3` *(ViLM)* | `PhoGPT-4B-Chat` *(VinAI)* | `Meiiie Ngo 1.2` *(Neko Core)* | **`River Long`** *(Dự án của bạn)* |
| :--- | :--- | :--- | :--- | :--- |
| **Cách huấn luyện** | **CPT + SFT** từ `BLOOMZ-7B1` | **From Scratch** (`102B` tok) + SFT | **From Scratch** (`25B` tok) + RL/Zero | **From Scratch 100% Rust** |
| **Kiến trúc** | `BLOOM` (`ALiBi`, `LayerNorm`, `GELU`) | `MPT` (`ALiBi`, `LayerNorm`, `FlashAttn`) | `MeiiieV2` (`GQA`, `QK-Norm`, `Engram`...) | **`Pre-RMSNorm + RoPE + SwiGLU + Tied`** |
| **Tokenizer (`V`)** | **`250,880`** *(đa ngôn ngữ, phình nặng)* | **`20,480`** *(thuần Việt, 5.15 B/tok)* | **`32,768`** *(thuần Việt, 5.15 B/tok)* | **`16,384`** *(thuần Việt, tối ưu 10M–50M)* |
| **Dữ liệu chính** | `12 GB` tin tức + `600K` SFT (`OpenOrca-Viet`) | `482 GB` (>95% web/báo + Luật/Sách/Y tế) | `25B` tok sạch + hội thoại người thật (`LOSRA-Zero`) | **~3 GB 9 nhóm 100% người viết thật** |
| **Đánh giá thực tế** | Trôi chảy bề mặt, dễ hallucination & giọng dịch máy | Văn phong/tin tức VN mạnh, STEM yếu (`VMLU 28.2%`) | Văn chương/tin tức mạnh ở cỡ 1B, `VMLU 23.9%` | Làm chủ 100% lõi Rust ML & hệ thống |

---

## 3. 4 Bài học Tránh "Vết xe đổ" cho `River Long`

1. **Không dùng tokenizer đa ngôn ngữ phình to (`250,880`):** Trên model nhỏ `10M–50M`, nếu dùng vocab đa ngôn ngữ thì riêng Embedding sẽ nuốt sạch ngân sách tham số. Bộ `V = 16,384` thuần Việt giúp dồn phần lớn tham số vào các tầng Transformer.
2. **Chặn tuyệt đối SFT dịch máy / AI-generated (`OpenOrca-Viet`):** Dữ liệu dịch/tổng hợp từ GPT tiếng Anh tạo ra giọng văn khuôn sáo (*"trợ lý trí tuệ nhân tạo..."*) và tỷ lệ hallucination cao trong các nghiên cứu đánh giá độc lập (Stanford/HCMUT). **Tuyệt đối không trộn `OpenOrca-Viet` hay dataset tương tự vào corpus của `River Long`.**
3. **Không đánh đồng "chat mượt nhờ SFT" với "hiểu tiếng Việt nhờ Pretraining":** `Vietcuna` chỉ CPT `12 GB` báo chí rồi dựa vào `600K` SFT nên nền tri thức tiếng Việt còn mỏng. `River Long` ưu tiên làm sạch **Pretraining 9 nhóm** ngay từ gốc.
4. **Kiên định kiến trúc họ LLaMA (`Pre-RMSNorm + RoPE + SwiGLU + Weight Tying`):** Đúng chuẩn hiện đại trong [src/model.rs](../../src/model.rs) mà ngay cả tác giả `Vietcuna` cũng phải chuyển sang (`VinaLLaMA`).
