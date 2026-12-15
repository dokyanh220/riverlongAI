# Báo cáo Đánh giá & Model Card M4: `River Long 10M` (`EVAL_10M`)

**Tài liệu số:** 13 · **Phạm vi:** Tổng kết kết quả huấn luyện `M4` (`10M`, `6,483` steps trên Kaggle GPU T4 Free), so sánh mẫu sinh giữa Greedy (`eval`) và KV-Cache Sampling (`riverlong-infer`), công bố trung thực các giới hạn của mô hình và kế hoạch nâng cấp sang `M5` (`50M`).  
**Liên kết liên quan:** [EVALUATION_PLAN.md](./EVALUATION_PLAN.md) · [METRICS_GLOSSARY.md](./METRICS_GLOSSARY.md) · [ROADMAP.md](../overview/ROADMAP.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md)

---

## 1. Thông số Mô hình & Huấn luyện (`M4` — Kaggle Free T4)

| Hạng mục | Giá trị thực tế |
| :--- | :--- |
| **File cấu hình** | `configs/10m_kaggle_t4.toml` (`V = 16,384`, `L = 8`, `d = 256`, `h = 4`, `d_ff = 704`, `S = 512`) |
| **Tổng tham số (Weight Tied)** | **`10,621,184`** (`4,194,304` Embedding + `6,426,880` Transformer) |
| **Kích thước file trọng số (`model.bpk`)** | **`42,491,648` bytes (`40.52 MiB` FP32)** |
| **Số bước & Tokens đã học** | **`6,483 / 6,483` steps** · **`212,434,944` tokens** (`~20N` Chinchilla ratio) |
| **Hiệu năng phần cứng** | `~1,880.5 GFLOPS` trên Kaggle T4 (`riverlong-cuda bench`) · `238–291 tok/s` inference CPU (`riverlong-infer`) |

---

## 2. Kết quả Định lượng (`eval_latest.json` tại step `6,483`)

| Chỉ số | Giá trị đo được | Ngưỡng Pass Gate M4 (`ROADMAP.md`) | Đánh giá |
| :--- | :---: | :---: | :--- |
| **`val_loss`** | **`3.5562`** | `~3.5 – 4.2` | Đạt đáy vùng mục tiêu |
| **`perplexity`** | **`35.03`** | `~33 – 66` | Đạt chuẩn |
| **`bpb`** | **`1.1444` bits/byte** | ~`1.1 – 1.4` | Tốt ở quy mô `10M` |
| **`prose_bytes_per_token`** | **`4.483` B/tok** | `~4.3 – 4.8` | Nén âm tiết tiếng Việt tốt |
| **`utf8_replacement_rate`** | **`0.0` (`5/5` probes)** | `0.0` | Không vỡ ký tự UTF-8 |
| **`repeated_trigram_fraction`** *(Greedy)* | `0.075 – 0.621` | N/A *(chưa phạt lặp)* | Bị kẹt vòng lặp ở Greedy `argmax` |

---

## 3. So sánh Mẫu sinh Thực tế: Greedy (`eval`) vs KV-Cache Sampling (`riverlong-infer`)

### A. 5 mẫu Greedy Decoding trong `eval_latest.json` (`T = 0`, không `repetition_penalty`)
1. `"Nước sôi ở 100 độ C vì"` $\rightarrow$ nối đúng ngữ pháp câu đầu (*"...vì nước sôi."*), sau đó kẹt lặp vô tận `"Nước sôi\n\nNước sôi..."` (`repeated_trigram = 0.621`).
2. `"Trong tiếng Việt, dấu thanh điệu có vai trò"` $\rightarrow$ câu đầu ổn, sau đó trôi sang khuôn mẫu Wikipedia bài hát (*`"...của một số bài hát... như 'Let's Love' (tiếng Anh: 'Let's Love'"`*).
3. `"Để học lập trình Rust hiệu quả, người mới bắt đầu nên"` $\rightarrow$ nối đúng mạch mở đầu (*"...học được một số kiến thức..."*), rồi lặp `"về các vấn đề về các vấn đề..."` (`0.621`).
4. `"Câu hỏi: Vì sao bầu trời có màu xanh? Trả lời:"` $\rightarrow$ lặp `"- Tôi không biết."` (`0.568`).
5. `"Chào bạn, hôm nay công việc của bạn"` $\rightarrow$ nối tự nhiên *"sẽ được thực hiện."* rồi lặp mẫu điều kiện `"Nếu bạn không có bất kỳ điều gì..."` (`0.304`).

### B. Khi bật KV-Cache Sampling (`riverlong-infer`, `--temp 0.7 --top-p 0.9 --rep-penalty 1.15`)
- **Tốc độ CPU thực đo:** **`238.0 – 291.2 tok/s`** (vượt xa ngưỡng $\ge 15\text{–}30\text{ tok/s}$ của M6).
- **Thoát vòng lặp hoàn toàn:**
  - *"Để học lập trình Rust hiệu quả, người mới bắt đầu nên sử dụng phương pháp dạy học để làm bài tập..."* (`255.4 tok/s`).
  - *"1 + 1 bằng bao nhiêu?"* $\rightarrow$ tự chuyển sang văn phong đề bài Toán có ký hiệu LaTeX `\(...\)`, `x = 1`, `y^3` (`270.9 tok/s`).
  - *"nước sôi ở nhiệt độ"* $\rightarrow$ sinh văn phong đo đạc khoa học (`°C`, `g/l`, `mm mỗi giờ`) (`284.1 tok/s`).

---

## 4. Công bố Trung thực Giới hạn (`Model Card`) & Nâng cấp cho M5 (`50M`)

1. **Là Base Model Pretraining (chưa SFT):** Khi gặp câu hỏi (`1 + 1 bằng bao nhiêu`, `Thủ đô của Việt Nam là gì`), model nhận diện đây là văn bản mở đầu bài tập/tiểu thuyết nên viết tiếp thay vì trả lời trực tiếp.
2. **Giới hạn dung lượng nhớ của `6.43M` Transformer params:** Chưa đủ sức ghi nhớ sự thật cố định (*Hà Nội*, *100 °C*) hay tính toán (`1 + 1`, `2 + 2`), dẫn tới bịa số liệu (`khoảng 5 °C`, `2.000-2m`).
3. **Hành động chuẩn bị trước khi train M5 (`50M`, `15,044` steps, `985.92M` tokens):**
   - Nâng dữ liệu 100% nguồn người viết thật lên **`~5.0 GB` thô** (`scripts/fetch_vn_corpus.py --scale 1.67`), lọc bỏ stub Wikipedia bài hát/đĩa đơn ngắn và ưu tiên giáo trình, bài giải thích nhân quả, chứng minh tự nhiên của người thật (`KW_REASONING`).
   - Mở rộng `src/eval.rs` từ 5 lên **15 probes** chia 3 nhóm (`fact`, `math`, `reasoning`) để theo dõi tiến bộ thực chất ở `50M`.
