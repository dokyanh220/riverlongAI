# EVALUATION PLAN: Hệ thống Giám sát, Kiểm thử Toán học & Đánh giá Tiếng Việt

**Tài liệu số:** 08 · **Phạm vi:** Hệ thống 7 chỉ số theo dõi training, 7 bài kiểm thử từ mức độ toán học đến chất lượng ngôn ngữ tiếng Việt với ngưỡng Pass/Fail rõ ràng, tránh ngộ nhận "loss giảm = hiểu ngôn ngữ".  
**Liên kết liên quan:** [TRAINING_STRATEGY.md](../training/TRAINING_STRATEGY.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md) · [MEIIIE_COMPARISON_AND_METHODOLOGY.md](../overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](../overview/PHOGPT_REFERENCE_AND_LEARNINGS.md) · [METRICS_GLOSSARY.md](./METRICS_GLOSSARY.md)

---

## 1. Nguyên tắc Đánh giá Cốt lõi

Không đánh giá mô hình chỉ dựa vào việc nó *sinh được vài câu tiếng Việt trôi chảy* hay nhìn *Training Loss đi xuống*. Một hệ thống đánh giá nghiêm túc phải trả lời 3 câu hỏi độc lập:
1. **Toán học & Code có đúng không?** (Gradient có chảy đủ mọi lớp không? Checkpoint resume có chính xác không?)
2. **Phần cứng có được khai thác hợp lý không?** (Tokens/sec, MFU và Peak VRAM có khớp dự toán không?)
3. **Chất lượng ngôn ngữ tiếng Việt thực tế đến đâu?** (Tỷ lệ lặp từ, vỡ dấu UTF-8, ngữ pháp, sự khác biệt giữa ghi nhớ bề mặt và hiểu nhân quả).

---

## 2. Bảy Chỉ số Theo dõi Liên tục (Telemetry Metrics)

Module `logging.rs` ghi nhận toàn bộ 7 chỉ số này ra `metrics.jsonl` và stdout trong suốt quá trình training:

| Chỉ số | Công thức / Nguồn đo | Tần suất | Mục đích & Ngưỡng cảnh báo |
| :--- | :--- | :---: | :--- |
| **1. Training Loss** | Cross-Entropy trung bình trên Effective Batch ($\mathcal{L}_{\text{train}}$) | Mỗi `20` steps | Phải giảm ổn định từ mức lý thuyết khởi đầu $\ln(V) \approx \ln(16384) = 9.704$. |
| **2. Validation Loss** | Cross-Entropy trung bình trên `val.bin` cố định (`64` batches, không gradient) | Mỗi `250–500` steps | Phát hiện overfitting nếu $\mathcal{L}_{\text{val}}$ ngừng giảm hoặc tăng trong khi $\mathcal{L}_{\text{train}}$ vẫn giảm. |
| **3. Perplexity + `BPC`/`BPB`** | $\text{PPL} = e^{\mathcal{L}_{\text{val}}}$; $\text{BPC} = \frac{\mathcal{L}_{\text{val}} \cdot N_{\text{tok}}}{\ln(2) \cdot N_{\text{chars}}}$ | Mỗi `250–500` steps | `PPL` đo độ bất ngờ trên vocab `16K`; **`BPC`/`BPB`** (kế thừa từ `Meiiie-LLM`) giúp so sánh công bằng kể cả khi thay đổi tokenizer sau này. |
| **4. Tokens per Second** | $\frac{\text{eff\_tokens\_per\_step}}{\Delta t_{\text{step}}} \quad \text{và} \quad \text{MFU} = \frac{\text{tok/s} \times \text{FLOPs/tok}}{\text{Peak TFLOPS}}$ | Mỗi `20` steps | Phát hiện nghẽn Data Loader CPU hoặc cấu hình `micro_batch` quá nhỏ. |
| **5. Training Time** | Tổng thời gian thực tế (`wall_clock_sec`) & dự báo ETA đến `max_steps` | Liên tục | Kích hoạt dừng êm tại `--max-wall-hours 10.5` trước khi Kaggle ngắt phiên. |
| **6. GPU Memory** | VRAM cấp phát đỉnh (`nvidia-smi` / CUDA memory info) | Mỗi `250` steps | Đảm bảo không rò rỉ bộ nhớ (memory leak) qua các vòng lặp dài ngày. |
| **7. Global Gradient Norm** | $\|g\|_2 = \sqrt{\sum_p \|g_p\|_2^2}$ trước khi clipping | Mỗi step cập nhật | Cảnh báo sớm bùng nổ gradient (spike $> 5.0$ liên tiếp) hoặc triệt tiêu gradient ($< 10^{-4}$). |

---

## 3. Bảy Bài Kiểm thử Bắt buộc (Từ Unit Math đến Ngôn ngữ)

### Test 1: Overfit một Micro-Batch nhỏ (Sanity Check)
- **Cách thực hiện:** Chạy trên model `1M` (CPU `burn-flex`) hoặc `10M` với **duy nhất 1 batch cố định** (`B = 4, S = 128`, Weight Decay = `0.0`, Dropout = `0.0`) trong `300–500` bước AdamW (`lr = 1e-3`).
- **Ngưỡng Pass:** Training loss bắt buộc giảm liên tục từ `~8.3–9.7` xuống **`< 0.05`** (xác suất dự đoán đúng token tiếp theo $> 95\%$).
- **Nếu Fail:** Chắc chắn có lỗi nghiêm trọng ở phép dịch `(x, y)`, Causal Mask, RoPE, hoặc Optimizer không cập nhật tham số. **Cấm chuyển lên GPU trước khi pass bài test này.**

### Test 2: Gradient Validation (Kiểm tra Đạo hàm Ngược)
- **Cách thực hiện:**
  1. *Finite-Difference Check* trên mô hình siêu nhỏ (`L=1, d=8, V=16, S=4`) ở `f64`/`f32`: làm nhiễu từng tham số mẫu $\theta_i \pm \varepsilon$ ($\varepsilon = 10^{-3}$), so sánh $\frac{\mathcal{L}(\theta_i + \varepsilon) - \mathcal{L}(\theta_i - \varepsilon)}{2\varepsilon}$ với gradient từ `.backward()`.
  2. *Full-Graph Grad Audit* trên model `1M`: sau 1 bước `.backward()`, duyệt tất cả parameter tensors trong model.
- **Ngưỡng Pass:** Sai số tương đối giữa autograd và finite-difference `< 1e-2` (ở `f32`), **100% parameter đều có gradient khác `None`**, không toàn `0.0` (kiểm chứng Weight Tying và mọi nhánh SwiGLU/MHA/RMSNorm đều nối thông đồ thị), và không có `NaN`/`Inf`.

### Test 3: Checkpoint Recovery Determinism
- **Cách thực hiện:**
  - Chạy **Run A** liên tục từ step `0` đến step `20` với seed cố định `42`. Ghi lại vector `loss[11..=20]`.
  - Chạy **Run B** từ step `0` đến `10`, lưu atomic checkpoint, hủy toàn bộ tiến trình, khởi tạo lại từ `--resume ckpt_10` và chạy tiếp `11..=20`.
- **Ngưỡng Pass:** Sai lệch tuyệt đối giữa hai đường chạy `|loss_A[t] - loss_B[t]| < 1e-5` ở mọi bước `11..=20` (trên CPU tất định; trên GPU CUDA cho phép sai số tích lũy dấu phẩy động không quá `1e-4` nhưng đường cong phải khớp nhau hoàn toàn).

### Test 4: Held-Out Perplexity & `BPC`/`BPB` theo từng Nhóm Dữ liệu
- **Cách thực hiện:** Chia `val.bin` / `test.bin` giữ riêng thành 3 lát cắt tách biệt theo nguồn: **Wikipedia/Kiến thức**, **Web tự nhiên (FineWeb-2)** và **Hội thoại/Q&A (OASST1)**.
- **Ngưỡng kỳ vọng tham khảo cho `50M` (`V = 16,384`, ~1B tokens):**
  - Loss khởi đầu (random init): `~9.70` (`PPL ≈ 16,384`).
  - Mục tiêu sau `1B` tokens: `val_loss` chung giảm xuống vùng **`~2.8 – 3.5`** (`PPL ≈ 16 – 33`, `BPB ≈ 0.95 – 1.20` bits/byte). *(Lưu ý: Wikipedia thường có PPL thấp hơn văn bản web tự do).*

#### Mốc Đối chứng Công khai Tiếng Việt (Tham khảo Quy mô Lớn)
| Mô hình | Params / Tokens | Prose BPB ($\downarrow$) | News BPB ($\downarrow$) | Density ($\uparrow$) | Literary Soul ($\uparrow$) | VMLU ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`PhoGPT-4B-Chat`** | `3.69B` · `102B` scratch | `0.782` | `0.569` | `5.15 B/tok` | `83.3%` | `28.2%` |
| **`Meiiie Ngo 1.2`** | `0.99B` · `25B` scratch | `0.704` | `0.702` | `5.15 B/tok` | `83.3%` | `23.9%` |

### Test 5: Text Completion & Vietnamese Generation Probe Suite
- **Cách thực hiện:** Duy trì cố định bộ **50 prompt tiếng Việt** chia đều 5 nhóm (10 prompt/nhóm) để kiểm tra sau mỗi `2,000` bước và ở mô hình cuối:
  1. *Hoàn thành câu phổ thông & ngữ pháp* (ví dụ: `"Vào buổi sáng mùa thu, mặt hồ phẳng lặng..."`).
  2. *Kiến thức phổ thông cơ bản* (ví dụ: `"Nước sôi ở nhiệt độ bao nhiêu độ C..."`).
  3. *Hội thoại tự nhiên* (ví dụ: `"Chào bạn, hôm nay thời tiết thế nào..."`).
  4. *Giải thích / hướng dẫn từng bước* (ví dụ: `"Để nấu một ấm trà ngon, trước tiên cần..."`).
  5. *Văn phong kỹ thuật / lập trình* (ví dụ: `"Ngôn ngữ lập trình Rust nổi bật nhờ cơ chế..."`).
- Chạy cả **Greedy decoding** ($T = 0$) lẫn **Nucleus sampling** ($T = 0.7$, `top_p = 0.9`, `repetition_penalty = 1.15`, `max_new_tokens = 96`).

### Test 6: Đánh giá Khả năng Tạo câu có Ngữ pháp, Dấu thanh & Độ tự nhiên
Kết hợp **4 chỉ số bề mặt tự động** (kế thừa `Meiiie/eval_vn.py`) + **chấm thủ công 50 mẫu**:
- `utf8_replacement_rate == 0.0` (tuyệt đối không xuất hiện ký tự lỗi `\u{FFFD}` hay âm tiết bị gãy mã UTF-8).
- `mean_distinct_2 >= 0.75` và `mean_distinct_3 >= 0.85` (đo độ đa dạng cụm 2-từ và 3-từ, tránh sáo rỗng).
- Kiểm tra tỷ lệ từ đúng chính tả tiếng Việt & đặt dấu thanh điệu hợp lệ (tỷ lệ âm tiết sinh ra khớp từ điển âm tiết tiếng Việt $\ge 92\%$ ở cấu trúc `50M`).
- **Rubric chấm thủ công (thang 0–2 mỗi tiêu chí trên 50 prompt):** (a) Đúng ngữ pháp tiếng Việt (Chủ-Vị-Tân), (b) Mạch lạc với ngữ cảnh prompt trong 2–3 câu đầu, (c) Tự nhiên, không giống văn dịch máy.

### Test 7: Kiểm tra Hiện tượng Lặp Token (Degeneration) & Hallucination
- **Kiểm tra lặp token (`repeated_trigram_fraction`):**
  - Đo tỷ lệ 3-gram lặp lại trên 50 đoạn sinh 128 token ở chế độ Greedy ($T=0$). Một model bị lỗi masking hoặc thiếu dữ liệu đa dạng thường rơi vào vòng lặp vô tận (ví dụ: *"và các bạn có thể và các bạn có thể..."*).
  - **Ngưỡng Pass (với sampling `rep_penalty=1.15`):** `mean_repeated_trigram < 0.08` (dưới 8%).
- **Kiểm tra Hallucination & Trung thực giới hạn năng lực:**
  - Chạy **15 câu hỏi sự kiện/nhân quả tiếng Việt cụ thể** (ví dụ ngày tháng lịch sử, định nghĩa khoa học chi tiết, phép tính nhiều bước — tham khảo cách đánh giá kiến thức địa phương Việt Nam kiểu **`ViTruthfulQA`** trong báo cáo `PhoGPT`).
  - Ghi nhận thẳng thắn tỷ lệ mô hình **bịa đặt tự tin** (ví dụ ghép sai tên nhân vật với sự kiện, sai số liệu). Điều này giúp khẳng định trực quan trong báo cáo đánh giá rằng: *model `10M`–`50M` học được cấu trúc ngôn ngữ và văn phong tiếng Việt tốt, nhưng không thể thay thế kho tri thức thực tế hay suy luận chính xác.*
