# Từ điển Thông số Đánh giá & Huấn luyện (`METRICS_GLOSSARY`)

**Chức năng:** Giải thích dễ hiểu toàn bộ các thông số xuất hiện trong `metrics.jsonl`, lệnh `riverlong eval`, `riverlong audit-tok` và `DATA_LEDGER.json` — kèm công thức, ngưỡng kỳ vọng cho model nhỏ (`10M`–`50M`) và cách chẩn đoán khi chỉ số bất thường.  
**Liên kết liên quan:** [EVALUATION_PLAN.md](../evaluation/EVALUATION_PLAN.md) · [TRAINING_STRATEGY.md](../training/TRAINING_STRATEGY.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](../overview/PHOGPT_REFERENCE_AND_LEARNINGS.md) · [VIETCUNA_REFERENCE_AND_LEARNINGS.md](../overview/VIETCUNA_REFERENCE_AND_LEARNINGS.md)

---

## 1. Nhóm Thông số Loss & Khả năng Dự đoán Ngôn ngữ

| Thông số | Tên đầy đủ | Ý nghĩa trực quan | Hướng tốt |
| :--- | :--- | :--- | :---: |
| **`train_loss`** | Training Cross-Entropy Loss | Mức độ "bất ngờ" trung bình của model khi đoán token tiếp theo trên **dữ liệu đang học**. | Càng nhỏ càng tốt ($\downarrow$) |
| **`val_loss`** | Validation Cross-Entropy Loss | Mức độ "bất ngờ" trên **tập kiểm định chưa từng thấy (`val.bin`)**. Đây là thước đo chính để biết model học thật hay học vẹt. | Càng nhỏ càng tốt ($\downarrow$) |
| **`PPL`** | Perplexity ($\exp(\text{loss})$) | Trung bình tại mỗi vị trí, model đang phân vân giữa **bao nhiêu token ứng viên** có xác suất ngang nhau. Ví dụ `PPL = 30` nghĩa là model thu hẹp từ `16,384` từ xuống còn khoảng `30` lựa chọn hợp lý. | Càng nhỏ càng tốt ($\downarrow$) |
| **`BPB`** | Bits Per Byte | Số bit thông tin cần thiết để mã hóa **1 byte UTF-8** văn bản tiếng Việt. **Bất biến theo tokenizer** — dùng để so sánh công bằng giữa mọi model/vocab khác nhau (`2K`, `16K`, `32K`). | Càng nhỏ càng tốt ($\downarrow$) |
| **`BPC`** | Bits Per Character | Tương tự `BPB` nhưng tính trên **1 ký tự Unicode** thay vì 1 byte (hữu ích vì 1 chữ tiếng Việt có dấu tốn 2–3 bytes UTF-8). | Càng nhỏ càng tốt ($\downarrow$) |

### Công thức liên hệ
$$\text{PPL} = e^{\text{val\_loss}}, \qquad \text{BPB} = \frac{\text{val\_loss}}{\ln(2) \times \text{bytes\_per\_token}}$$

### Mốc tham chiếu thực tế cho `River Long` (`V = 16,384`)
- **Lúc vừa khởi tạo ngẫu nhiên (step 0):** $\text{loss} \approx \ln(16{,}384) \approx 9.70$, $\text{PPL} \approx 16{,}384$.
- **M4 (`10M`, ~212M tokens):** `val_loss` kỳ vọng **`~3.5 – 4.2`** (`PPL ~33 – 66`, `BPB ~1.1 – 1.4`).
- **M5 (`50M`, ~1B tokens):** `val_loss` kỳ vọng **`~2.7 – 3.3`** (`PPL ~15 – 27`, `BPB ~0.85 – 1.1`).
- *(Tham chiếu model lớn: `PhoGPT-4B-Chat` `3.7B` / `102B` tokens đạt `News BPB 0.569`, `Prose BPB 0.782`, `Overall Unseen BPB 0.592`; `Meiiie Ngo 1.2` `0.99B` / `25B` tokens đạt `BPB ~0.70 – 0.72` trên văn xuôi/tin tức tiếng Việt).*

> [!IMPORTANT]
> **Vì sao không so sánh `val_loss` hay `PPL` giữa hai tokenizer khác nhau?**  
> Tokenizer `2K` xẻ một từ thành nhiều mảnh dễ đoán hơn nên `val_loss` có thể trông thấp hơn tokenizer `16K`, nhưng thực chất không giỏi hơn. Chỉ **`BPB` (Bits Per Byte)** mới so sánh công bằng giữa các cỡ từ vựng khác nhau.

---

## 2. Nhóm Thông số Động lực Huấn luyện (`metrics.jsonl`)

- **`grad_norm` (Global L2 Gradient Norm):** Độ dài vector đạo hàm gộp của toàn bộ tham số trước khi cắt (`grad_clip = 1.0`).
  - *Bình thường:* Ban đầu cao (`~2–10`), sau warmup ổn định quanh **`0.3 – 1.5`**.
  - *Cảnh báo:* Nếu nhảy vọt đột ngột (`> 10` hoặc `NaN`/`Inf`), Pre-step Guard sẽ tự hủy bước cập nhật đó để bảo vệ trọng số; nếu xảy ra liên tục cần hạ `peak_lr`.
- **`lr` (Learning Rate):** Tốc độ cập nhật trọng số tại bước hiện tại (tăng tuyến tính trong `warmup_steps`, rồi giảm dần theo đường cong Cosine về `min_lr`).
- **`tokens_seen`:** Tổng số token model đã học từ bước 0 (`step × micro_batch × grad_accum × max_seq_len`).
- **`tok_per_sec`:** Tốc độ huấn luyện thực tế (số token xử lý mỗi giây trên GPU/CPU).
- **`MFU` (Model FLOPs Utilization):** Tỷ lệ % sức mạnh tính toán thực tế sử dụng được so với lý thuyết của GPU (với Burn FP32 trên T4, mức `25%–45%` là tốt).

---

## 3. Nhóm Thông số Chất lượng Tokenizer & Dữ liệu

- **`prose_bytes_per_token` (Mật độ nén):** Trung bình 1 token chứa bao nhiêu byte UTF-8 văn bản tiếng Việt.
  - Càng cao càng tiết kiệm context window (`2K` dev $\approx 3.3$ B/tok; `16K` mục tiêu **`~4.3 – 4.8` B/tok**; chuẩn tham chiếu **`5.15` B/tok** ở cả `PhoGPT-4B` [`V=20,480`] lẫn `Meiiie Ngo 1.2` [`V=32,768`]).
- **`kieu_split_syllable_rate`:** Tỷ lệ âm tiết tiếng Việt trong 16 câu *Truyện Kiều* bị tokenizer xẻ thành từ 2 mảnh trở lên. Càng gần `0%` càng tốt (chứng tỏ tokenizer gom trọn âm tiết có dấu thành 1 token).
- **`train_eval_overlap` (`DATA_LEDGER.json`):** Số văn bản xuất hiện đồng thời ở `train` và `val`/`test`. **Bắt buộc phải bằng `0`** (nếu $> 0$ nghĩa là bị rò rỉ dữ liệu, `val_loss` không còn đáng tin).

---

## 4. Nhóm Thông số Chất lượng Văn bản Sinh ra (`riverlong eval`)

- **`utf8_replacement_rate`:** Tỷ lệ ký tự lỗi vỡ bảng mã (`\u{FFFD}` — dấu ``) trong văn bản sinh ra. **Bắt buộc phải bằng `0.0`**; nếu $> 0$ nghĩa là tokenizer hoặc bước decode bị cắt đứt giữa chuỗi byte UTF-8.
- **`repeated_trigram_fraction`:** Tỷ lệ cụm 3 từ liên tiếp bị lặp lại trong đoạn văn sinh ra.
  - Ở greedy decoding model nhỏ rất dễ lặp (`> 0.15`), nên ở M6 (`riverlong-infer`) sẽ dùng `top_p` + `repetition_penalty` để kéo chỉ số này xuống **`< 0.08`**.

---

## 5. Bảng Chẩn đoán Nhanh khi Train

| Hiện tượng quan sát được | Nguyên nhân khả dĩ | Cách xử lý |
| :--- | :--- | :--- |
| `train_loss` giảm sâu nhưng `val_loss` đứng yên hoặc tăng | **Overfitting** (học vẹt do corpus quá nhỏ hoặc lặp nhiều epoch) | Tăng dung lượng corpus (đảm bảo $\ge 1$ epoch sạch) hoặc tăng `weight_decay`. |
| `train_loss` đi ngang quanh `~9.7` sau 300 bước | `peak_lr` quá nhỏ, quên gọi `optimizer.step`, hoặc lỗi mask/shift | Kiểm tra `grad_norm` khác 0, chạy lại `test_overfit_one_batch`. |
| `grad_norm` tăng vọt liên tục, `loss` nhảy spike | `peak_lr` quá cao hoặc dữ liệu có văn bản dị thường | Giảm `peak_lr` đi 2x, kiểm tra `DATA_LEDGER.json`. |
| `val_loss` thấp nhưng sinh toàn dấu `,` hoặc lặp cụm từ | Model mới train quá ít bước hoặc đang dùng `greedy` decoding | Đợi qua ít nhất `2,000+` bước rồi đánh giá; sang M6 dùng `top_p` + `repetition_penalty`. |

---

## 6. Thuật ngữ Kiến trúc, Huấn luyện & Benchmark Tham khảo

| Thuật ngữ | Giải thích ngắn gọn | Ý nghĩa đối với `River Long` |
| :--- | :--- | :--- |
| **`Chinchilla Ratio`** | Tỷ lệ $\text{Tokens} / \text{Params}$ tối ưu để model không bị thiếu dữ liệu (thường **`~20×`** trở lên). | Xác nhận ở `PhoGPT-4B` (`~27.6×` thắng `7B5`); `River Long` giữ `20×` (`10M` $\rightarrow$ `212M` tok, `50M` $\rightarrow$ `986M` tok). |
| **`Epoch`** | Một lượt mô hình duyệt qua hết toàn bộ tập `train.bin`. | Tránh lặp quá 2–3 epoch kẻo overfit; `50M` chạy ~1.5–2 epochs trên bộ ~3 GB sạch (tương đồng `2 epochs` của `PhoGPT-4B`). |
| **`RoPE` vs `ALiBi`** | Hai cơ chế mã hóa vị trí token: `RoPE` quay cặp vector $Q, K$; `ALiBi` (`PhoGPT`) cộng phạt tuyến tính vào attention scores. | `River Long` giữ `RoPE` (0 tham số học, chuẩn hiện đại tương thích KV-cache từng bước). |
| **`Pre-RMSNorm` vs `LayerNorm`** | Chuẩn hóa trước mỗi khối (`Pre-Norm`) chỉ dùng căn trung bình bình phương, bỏ phép trừ mean và bias. | Nhẹ hơn về băng thông nhớ GPU so với `LayerNorm` truyền thống trong `MPT/PhoGPT`. |
| **`SwiGLU` vs `GELU`** | Lớp FFN có cổng nhân (3 ma trận $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) thay cho MLP 2 ma trận `GELU`. | Hội tụ loss tốt hơn ở cùng ngân sách tham số. |
| **`Weight Tying`** | Dùng chung ma trận trọng số giữa Token Embedding và LM Head ($W_{\text{lm}} = E^T$). | Tiết kiệm `~8.39M` tham số (`~17%` tổng model `50M`) và ổn định không gian từ vựng. |
| **`SFT`** | *Supervised Fine-Tuning* — bước dạy model định dạng hội thoại/trả lời sau khi Pretraining xong (`PhoGPT-4B-Chat` dùng 70K + 290K). | Cắt bỏ ở v1 (`/ponytail`); chỉ xem xét sau khi Pretraining `M4–M5` ổn định. |
| **`CPT`** | *Continued Pre-Training* — huấn luyện tiếp trên trọng số có sẵn bằng dữ liệu/ngôn ngữ mới (`Vietcuna` CPT 12 GB lên nền `BLOOMZ`). | Khác với *Training from Scratch* từ khởi tạo ngẫu nhiên của `River Long`. |
| **`BLOOMZ` / `BigScience RAIL`** | Dòng mô hình gốc đa ngôn ngữ 46 thứ tiếng (`vocab_size = 250,880`, kiến trúc `ALiBi` + `LayerNorm`) và giấy phép mở có điều khoản hạn chế mà `Vietcuna` kế thừa. | Minh họa bẫy từ vựng phình to và hạn chế bản quyền kế thừa so với `16K` thuần Việt + Apache 2.0/BSD-3-Clause. |
| **`ViTruthfulQA`** | Bộ 199 câu hỏi kiểm chứng sự thật và kiến thức địa phương Việt Nam (dùng trong báo cáo `PhoGPT`). | Làm hình mẫu cho bộ câu hỏi kiểm tra hallucination tiếng Việt ở Test 7. |
| **`VMLU` / `VIVID` / `Literary Soul`** | Bộ benchmark trắc nghiệm kiến thức tổng hợp VN (`VMLU`), thành ngữ (`VIVID`, 200 câu) và văn phong văn học (`Literary Soul`). | Dùng để đối chiếu trung thực giới hạn của model nhỏ/trung bình với `PhoGPT-4B` và `Meiiie Ngo 1.2`. |
