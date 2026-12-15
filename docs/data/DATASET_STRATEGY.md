# DATASET STRATEGY: Kỹ thuật Dữ liệu & Tokenization Tiếng Việt

**Tài liệu số:** 05 · **Phạm vi:** Nguồn dữ liệu có giấy phép mở theo 9 nhóm người viết thật, thiết kế pipeline 8 công đoạn thuần Rust, lựa chọn Tokenizer cho tiếng Việt, chuẩn hóa Unicode NFC, chống data leakage, tỷ trọng phân phối và quy mô dữ liệu theo từng cỡ model.  
**Liên kết liên quan:** [MEIIIE_COMPARISON_AND_METHODOLOGY.md](../overview/MEIIIE_COMPARISON_AND_METHODOLOGY.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](../overview/PHOGPT_REFERENCE_AND_LEARNINGS.md) · [MODEL_DESIGN.md](../architecture/MODEL_DESIGN.md) · [TRAINING_STRATEGY.md](../training/TRAINING_STRATEGY.md)

---

## 1. Khảo sát Nguồn Dữ liệu Tiếng Việt & Giấy phép Sử dụng

Theo thống kê thực nghiệm (được xác nhận trong `Meiiie-LLM/research/27_*.md` và thông số HuggingFace 2025–2026), tổng kho văn bản tiếng Việt tự nhiên độc nhất trên Internet công khai đạt trần khoảng **`~65B – 100B` tokens** (trong đó `FineWeb-2 vie_Latn` chiếm `50.89B` từ trên `61.06M` văn bản). Với mục tiêu `~212M` tokens (`10M` model) đến `~1B` tokens (`50M` model), nguồn dữ liệu mở hiện có **dư thừa gấp 50–100 lần**, cho phép lọc cực kỳ khắt khe để chỉ giữ văn bản chất lượng cao.

### 1.1. Ánh xạ 6 Nhóm Dữ liệu sang Nguồn Giấy phép Mở Hợp lệ

| Nhóm dữ liệu yêu cầu | Nguồn đề xuất cụ thể | Giấy phép (License) | Quy mô tham chiếu & Vai trò |
| :--- | :--- | :--- | :--- |
| **1. Văn bản tiếng Việt tự nhiên** | **FineWeb-2 (`HuggingFaceFW/fineweb-2`, subset `vie_Latn`)** + **HPLT (`vi`)** | **ODC-By 1.0** *(FineWeb-2)* / **CC0 1.0** *(HPLT)* | FineWeb-2 `vie_Latn`: `61.06M` docs, `50.89B` words (`319.83 GB` UTF-8 / `121.19 GB` nén). HPLT `vi`: `~40.1M` docs (`~54 GB` nén). Chỉ trích xuất các shard đầu đã lọc sạch văn phong tự nhiên. |
| **2. Bài viết và tài liệu** | **FinePDFs (`vie_Latn`)** + Tập bài viết kỹ thuật/văn học chọn lọc từ **FineWeb-2** + **Wikisource VI** | **ODC-By 1.0** / **CC BY-SA** / Public Domain | Sách công cộng, luận văn, bài viết dài có cấu trúc đoạn văn chuẩn chỉnh giúp model học mạch văn dài (khác với tin ngắn). |
| **3. Kiến thức phổ thông** | **Vietnamese Wikipedia (`wikimedia/wikipedia`, `vi`)** + **Vietnamese Wikibooks** | **CC BY-SA 4.0** | Wikipedia VI (`~570 MB–1 GB` text gốc, `~1.28M` mục, `~250M–560M` tokens tùy tokenizer) là nguồn tri thức chuẩn xác, ít tiếng lóng/rác nhất. |
| **4. Hội thoại** | **OpenAssistant (`OASST1`, nhánh tiếng Việt)** + dữ liệu hội thoại mở cấp phép permissive | **Apache License 2.0** | Cung cấp cấu trúc lượt trao đổi tự nhiên, đại từ nhân xưng tiếng Việt đa dạng (*mình–bạn, em–anh/chị, tôi–bạn*). |
| **5. Hỏi đáp (Q&A)** | Các cặp hỏi-đáp trích xuất từ **OpenAssistant** + Q&A bách khoa mở (tổng hợp có kiểm soát từ nguồn CC BY-SA/Apache 2.0) | **Apache 2.0** / **CC BY-SA** | Giúp mô hình quen mẫu câu hỏi (`Vì sao...?`, `Làm thế nào...?`) và cấu trúc trả lời trực tiếp. |
| **6. Nội dung giải thích & hướng dẫn** | **Wikibooks VI**, WikiHow-style / tài liệu hướng dẫn kỹ thuật mở trong **FineWeb-2** & **FinePDFs** (lọc theo mật độ giải thích) | **ODC-By 1.0** / **CC BY-SA** | Bổ sung mạch suy luận nhân quả (*bởi vì, do đó, bước 1, bước 2*) — yếu tố sống còn cho các model nhỏ $\le 50\text{M}$. |

### 1.2. Cảnh báo Pháp lý (Những nguồn KHÔNG dùng làm nền tảng mặc định)
- **`UIT-ViQuAD` / `UIT-ViWikiQA`:** Mang giấy phép **CC BY-NC 4.0** (cấm sử dụng thương mại và một số bản dẫn xuất hạn chế phân phối lại). Chỉ dùng làm tham chiếu học thuật nội bộ nếu tuân thủ điều khoản phi thương mại, không trộn vào bộ pretraining mở.
- **`binhvq` Vietnamese News Corpus (`~19.3M–32M` bài, `~53 GB` text, `~4.07B` tokens):** Thu thập từ các báo điện tử thương mại Việt Nam nên không có giấy phép mở tái phân phối thương mại rõ ràng; hơn nữa báo thời sự chứa mật độ tri thức STEM thấp (đúng bài học từ `Meiiie-LLM`).

---

## 2. Pipeline 8 Công đoạn Thuần Rust (Zero Data Leakage)

Toàn bộ pipeline chạy **trên CPU đa nhân (`rayon`) trước khi mở phiên GPU**, ghi kết quả ra các shard nhị phân bất biến kèm sổ cái `DATA_LEDGER.json`.

```mermaid
flowchart LR
    S1["1. Raw Data (Parquet/JSONL)"] --> S2["2. Unicode NFC & Text Cleaning"]
    S2 --> S3["3. Hash-First Split (Train / Val / Test)"]
    S3 --> S4["4. Deduplication (Exact SHA-256 + LSH)"]
    S4 --> S5["5. Quality Filtering (VN Heuristics)"]
    S5 --> S6["6. Domain Mixing & Packing"]
    S6 --> S7["7. BPE Tokenization (tokenizers 1.0)"]
    S7 --> S8["8. Binary Shards (.bin + DATA_LEDGER)"]
```

*(Lưu ý thứ tự then chốt ở Bước 3 $\rightarrow$ 4: Trong sơ đồ logic truyền thống người ta hay ghi Split sau Filter/Dedup; tuy nhiên, để **chống Data Leakage tuyệt đối**, ta áp dụng bài học từ `Meiiie-LLM`: **gắn nhãn Train/Val/Test dựa trên `SHA-256` của văn bản đã chuẩn hóa NFC ngay trước khi dedup và lọc**, đảm bảo cùng một tài liệu hoặc các bản sao y hệt ở nhiều nguồn khác nhau luôn rơi vào đúng một rổ — không bao giờ bản sao lọt vào Train mà bản gốc nằm ở Val).*

### Chi tiết kỹ thuật 8 bước trong `src/data.rs`
1. **Raw Data Ingestion:** Đọc streaming theo batch từ Parquet (`parquet` crate) hoặc JSONL nén `zstd` để RAM giữ ổn định $< 2\text{ GB}$ ngay cả khi duyệt hàng chục GB văn bản.
2. **Unicode NFC & Text Cleaning:**
   - Chuẩn hóa mọi chuỗi sang **Unicode NFC** (`unicode_normalization::UnicodeNormalization::nfc`).
   - Chuẩn hóa xuống dòng (`\r\n`, `\u{2028}` $\rightarrow$ `\n`), xóa ký tự điều khiển vô hình (Zero-Width Space `\u{200B}`, BOM `\u{FEFF}`), chuẩn hóa khoảng trắng thừa.
   - Gỡ boilerplate web (URL, dòng *"Xem thêm"*, *"Bản quyền thuộc"*, *"Hotline"*, *"Đăng ký ngay"*, menu điều hướng ghép nối).
3. **Train / Validation / Test Split (Zero Leakage):**
   - Băm `doc_hash = sha256(nfc_text.as_bytes())`.
   - Lấy 4 byte đầu làm `u32` modulo `1000`: `0..=4` (0.5%) $\rightarrow$ **Test**, `5..=9` (0.5%) $\rightarrow$ **Validation**, `10..=999` (99.0%) $\rightarrow$ **Train**.
   - Với `1B` tokens (`50M`), `0.5%` tương đương **`~5M` tokens** cho Validation và **`~5M` tokens** cho Test — đủ lớn để đo Perplexity ổn định tới 3 chữ số thập phân.
   - **Cấm tuyệt đối:** Không cắt chuỗi dài thành các chunk trước rồi mới chia ngẫu nhiên (chunk-level split sẽ làm nửa đầu bài báo nằm ở Train, nửa sau nằm ở Val!).
4. **Deduplication (Chống lặp dữ liệu):**
   - **Tầng 1 (v1 Ponytail — bắt buộc):** Exact deduplication bằng `HashSet<[u8; 32]>` (hoặc `u64` SipHash/XXH3 rút gọn khi RAM eo hẹp; `10M` docs chỉ tốn ~320 MB cho `[u8; 32]`, quá nhẹ cho máy 16 GB RAM).
   - **Tầng 2 (Nâng cấp khi corpus $> 2\text{B}$ tokens):** Near-deduplication bằng **MinHash LSH** (5-gram ký tự/từ, Jaccard threshold $0.8$) hoặc Persistent `LSHBloom` (~200 MB bit-array cho 100M văn bản) để loại bỏ các bài báo xào nấu lại giữa `FineWeb-2` và `HPLT`.
5. **Quality Filtering (Đặc thù tiếng Việt):**
   - **Độ dài tối thiểu:** Bỏ đoạn văn $< 250$ ký tự (loại bỏ tiêu đề cụt, mảnh vỡ OCR).
   - **Tỷ lệ dấu tiếng Việt:** Tỷ lệ ký tự nguyên âm có dấu + `đ/Đ` trên tổng ký tự không phải khoảng trắng phải đạt $\ge 12\%$ (loại văn bản không dấu, tiếng Anh/rác code lạc vào, hoặc bảng số).
   - **Lọc rác đặc thù (kế thừa `Meiiie-LLM/meiiie/data_clean.py`):** Loại bỏ bài spam cờ bạc/nhà cái/cá độ, bài dịch máy Wikipedia bị gãy (`( ) là một`), truyện convert Trung Quốc dịch máy (`tiên hiệp, tu tiên, nguyên anh, trọng sinh, bản tọa, tại hạ`), và văn bản lặp trigram $> 15\%$ (`repeated_trigram_fraction`).
6. **Xử lý văn bản lỗi encoding:**
   - Từ chối ngay văn bản chứa ký tự thay thế `\u{FFFD}` (dấu hiệu vỡ UTF-8) hoặc chuỗi nghi ngờ chưa chuyển mã từ **TCVN3 / VNI-Windows** (ví dụ mật độ tổ hợp lạ `¸`, `µ`, `¶`, `¹`, `¨`, `©` xen giữa chữ cái Latin).
7. **Tokenization (`tokenizers v1.0.0`):**
   - Chèn token phân tách tài liệu `<|endoftext|>` ở cuối mỗi văn bản (và có thể gắn domain tag nhẹ như `<|wiki|>`, `<|hoithoai|>` nếu cần, hoặc giữ tối giản chỉ 4 special tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`).
   - Chạy `par_iter()` bằng `rayon` để encode song song trên mọi nhân CPU.
8. **Binary Dataset Format (`.bin` + `DATA_LEDGER.json`):**
   - Lưu file nhị phân thuần với **64-byte header cố định** (`magic: "RLDS"`, `version: u32`, `dtype: u16/u32`, `vocab_size: u32`, `total_tokens: u64`, `seed_hash`, `reserved`) nối tiếp bởi mảng **`u16` little-endian** liên tục (khi $V \le 65{,}535$, tiết kiệm 50% dung lượng ổ cứng so với `u32`).
   - Ghi sổ cái `DATA_LEDGER.json` (nguồn, revision, số văn bản giữ/loại, tỷ lệ từ chối từng lỗi, tổng tokens, SHA-256 file `.bin`) để truy vết 100% nguồn gốc.

---

## 3. Phân tích Chuyên sâu về Tiếng Việt & Tokenizer

### 3.1. So sánh BPE vs Unigram cho Tiếng Việt

| Tiêu chí | **Byte-Level BPE** *(Đề xuất)* | **Unigram LM (SentencePiece style)** |
| :--- | :--- | :--- |
| **Cơ chế** | Bắt đầu từ 256 byte UTF-8, gộp dần các cặp xuất hiện nhiều nhất. | Bắt đầu từ bộ từ lớn, cắt tỉa dần theo xác suất log-likelihood. |
| **An toàn UTF-8** | **Tuyệt đối 0 `<unk>`** nhờ byte fallback (mọi ký tự hiếm, emoji, toán học đều encode/decode không mất dấu). | Cần bật riêng `byte_fallback`; nếu không dễ rơi vào `<unk>` với chữ hiếm. |
| **Hiệu quả trên âm tiết Việt** | Vì tiếng Việt có ranh giới âm tiết bằng khoảng trắng (`học sinh`, `tiếng Việt`), Byte-Level BPE nhanh chóng gom trọn từng âm tiết phổ biến có dấu thành **1 token duy nhất** (đạt ~4.5–5.0 bytes/token ở `32K`). | Tương đương về tỷ lệ nén, đôi khi tách tốt hơn với từ đa âm tiết gốc Hán-Việt nhưng khó kiểm soát merge cố định. |
| **Hỗ trợ trong Rust (`tokenizers 1.0`)** | Hỗ trợ hạng nhất (`BPE` + `ByteLevel` + `NFC` + SIMD `tk_encode`). Đã kiểm chứng thực tế trên `Meiiie-LLM`. | Có hỗ trợ (`unigram` feature), ít ví dụ tuning ByteLevel cho tiếng Việt hơn. |

**Kết luận:** Chọn **Byte-Level BPE** với `NFC` normalizer và chuỗi pre-tokenizer `Sequence([Digits(individual_digits = true), ByteLevel(add_prefix_space = false)])` trong `src/tokenizer.rs` — vừa giữ an toàn UTF-8 như `meiiie/tokenizer_v2.py`, vừa tách từng chữ số đơn lẻ (học theo `Llama 2/3`, `Qwen`) để mô hình `50M` tự học số học tự nhiên hơn.

### 3.2. Kích thước Từ vựng (`vocab_size`) & Ảnh hưởng của Dấu tiếng Việt
Tiếng Việt có 134 nguyên âm có dấu (chữ hoa + thường × 6 thanh điệu × các mũ `ă, â, ê, ô, ơ, ư`) + `đ/Đ`, nhưng chỉ có khoảng **~7,000–8,000 âm tiết hợp lệ** thực dùng trong đời sống.
- Nếu `V` quá nhỏ (`4,096` như bản `1M` debug): Nhiều âm tiết có dấu hiếm (`khuỷu`, `nghiêng`, `ngoằn`) bị xẻ thành 2–3 mảnh subword $\rightarrow$ chuỗi token dài ra, tốn context window.
- Nếu `V` quá lớn (`65,536` hoặc `128,000`) cho model `10M`–`50M`: Riêng bảng Embedding $V \times d$ sẽ nuốt hết ngân sách tham số (ví dụ `65K × 512 = 33.5M` params!) và nhiều token hiếm không đủ số lần xuất hiện để học vector tốt.
- **Đề xuất tối ưu:**
  - **`V = 16,384`** dùng chung cho cả **`10M`, `50M`, `100M`**: Đủ phủ trọn ~98%+ âm tiết tiếng Việt thông dụng (mỗi âm tiết $\approx 1.05$–$1.20$ tokens) cộng các từ ghép phổ biến, ký tự Latin/số/dấu câu, trong khi chỉ chiếm `8.39M` params (17%) của model `50M`. Thực nghiệm từ `PhoGPT-4B` (VinAI) cũng xác nhận chỉ với **`V = 20,480`** thuần tiếng Việt đã đạt mật độ nén **`5.15 bytes/token`** — ngang ngửa bản `32,768` của `Meiiie Ngo 1.2`, chứng minh vùng `16K–20K` là điểm ngọt tối ưu cho tiếng Việt.
  - **`V = 4,096`** chỉ dùng cho unit test `1M`.
  - **`V = 32,768`** chỉ dùng nếu mở rộng lên `350M` (như `Meiiie-350M-v3` đạt `4.955 bytes/token`, `Meiiie Ngo 1.2` đạt `5.15 bytes/token`).
- **Kiểm tra chất lượng Tokenizer (Audit *Truyện Kiều*):** Kế thừa test từ `Meiiie`: đo `split_syllable_rate` trên 16 câu *Truyện Kiều* và `roundtrip_exact` (đảm bảo `decode(encode(text)) == text` 100% trên mọi nguyên âm có dấu).

### 3.3. Tác động Sống còn của Chuẩn hóa Unicode NFC
Trong tiếng Việt tồn tại hai bảng mã Unicode hợp lệ về mặt hiển thị nhưng khác nhau hoàn toàn về byte:
- **Dựng sẵn (NFC):** `"tiếng"` = 5 code points (`t`, `i`, `ế` = `\u{1EBF}`, `n`, `g`).
- **Tổ hợp (NFD — hay gặp từ macOS / PDF cũ):** `"tiếng"` = 7 code points (`t`, `i`, `e`, `\u{0302}`, `\u{0301}`, `n`, `g`).

Nếu không ép **NFC ngay đầu pipeline lẫn trong `Tokenizer` normalizer**, cùng một chữ `"tiếng"` sẽ bị tách thành hai chuỗi token khác nhau hoàn toàn, làm loãng từ vựng và khiến model sinh ra dấu thanh bị lệch hoặc vỡ UTF-8. Ngoài ra, giữ thống nhất quy tắc đặt dấu mới/cũ theo chuẩn NFC phổ biến của Wikipedia/FineWeb-2 (tuy nhiên vẫn giữ nguyên chính tả văn bản gốc nếu hợp lệ Unicode NFC để không làm biến dạng văn bản văn học).

---

## 4. Phân phối Dữ liệu theo 9 Nhóm (100% Nguồn Người Viết Thật) & Quy mô theo Cỡ Model

Rút kinh nghiệm kép từ **Cú vấp #2 của `Meiiie-LLM`** (để Wikipedia chỉ chiếm 4.1% khiến model không trả lời nổi câu hỏi khoa học phổ thông) và **`PhoGPT-4B`** (dù bổ sung 12 GB Pháp luật, 3 GB Sách, 1.5 GB Y tế, 1 GB Wiki nhưng >95% trong `482 GB` vẫn là `mC4`/`OSCAR`/báo chí khiến `VMLU` chỉ đạt `28.2%`), River Long phân bổ lại tỷ trọng theo **9 nhóm giàu tri thức và tuân thủ 4 nguyên tắc nguồn sạch (`LOSRA-Zero`)**:

1. **Không chủ động thu thập dữ liệu AI-generated** (`ShareGPT-vi`, `Alpaca-vi`, `UltraChat-vi`...).
2. **Không tự sinh hàng loạt Q&A để lấp dung lượng** — thiếu dữ liệu người thật ở nhóm nào thì dừng ở dung lượng thật của nhóm đó.
3. **Ưu tiên nguồn có tác giả hoặc xuất xứ xác định**, ghi nhận đầy đủ trong `SOURCES_MANIFEST.json`.
4. **Không mặc định mọi nội dung trên Hugging Face đều do con người viết** (kiểm tra kỹ và lọc khuôn sáo `ai_slop` trong `src/data.rs`).

| # | Nhóm (`scripts/fetch_vn_corpus.py`) | Mục tiêu thô (~3.0 GB) | Nguồn ưu tiên & Lưu ý lọc đặc thù |
| :-: | :--- | :---: | :--- |
| 1 | **`01_tong_quat`** | ~750 MB | `Wikipedia VI` (`20231101.vi`) + web/báo chí chọn lọc (`FineWeb-2` `vie_Latn`). |
| 2 | **`02_sach_van_hoc`** | ~450 MB | `Wikisource VI` (`20231201.vi`) + tác phẩm/phê bình văn học từ `FinePDFs` (chặn truyện convert Trung Quốc). |
| 3 | **`03_khoa_hoc`** | ~350 MB | Chuyên mục Toán, Lý, Hóa, Sinh, Thiên văn, Môi trường từ `Wikipedia VI` & `FinePDFs`. |
| 4 | **`04_giao_duc`** | ~350 MB | Giáo trình, bài giảng, tài liệu `.edu.vn` & `FinePDFs` (`vie_Latn`). |
| 5 | **`05_cong_nghe`** | ~200 MB | Bài giải thích kỹ thuật IT tiếng Việt (Rust, C/C++, Python, Linux, DB); **giữ ngưỡng `>= 12%` dấu tiếng Việt** để tránh lẫn code dump tiếng Anh. |
| 6 | **`06_hoi_thoai`** | ~200 MB | `OpenAssistant/oasst1` (nhánh `vi` người thật) + đối thoại văn học `Wikisource VI` (dừng ở dung lượng thật, không bù bằng AI). |
| 7 | **`07_phap_luat`** | ~150 MB | Văn bản pháp quy `.gov.vn` / `vbpl.vn` / `FinePDFs` (giữ ~5% để tránh model nhỏ nhiễm giọng công văn). |
| 8 | **`08_xa_hoi`** | ~350 MB | Lịch sử VN, địa lý, kinh tế, văn hóa, xã hội học từ `Wikipedia VI`, `Wikisource VI`, `FinePDFs`. |
| 9 | **`09_doi_song`** | ~200 MB | Sức khỏe cộng đồng, gia đình, tài chính cá nhân, kỹ năng sống (chặn spam/quảng cáo thuốc). |

*(Ghi chú: Bộ **~2.5–3.0 GB** dữ liệu thô 9 nhóm sau khi đóng gói đủ dùng 100% cho `10M` [`< 1` epoch] và tái sử dụng trực tiếp cho `50M` [`~1.5–2` epochs, tương đồng mức 2 epochs đã kiểm chứng hiệu quả ở `PhoGPT-4B`]).*

### Bảng Quy mô Dataset theo Từng Model Size

*(Quy đổi ước lượng bảo thủ cho tiếng Việt với BPE `16K`: ~1 token $\approx 4.2$ bytes UTF-8 sạch; tỷ lệ giữ lại sau lọc rác web ~40–55%, Wikipedia giữ ~85%)*:

| Cấu hình Model | Tokens Training ($20N$) | Tokens Val + Test (1%) | Dung lượng Binary `.bin` (`u16`) | Văn bản Sạch cần thiết (UTF-8) | Dữ liệu Thô cần tải (ước tính) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1M** (`1.09M`) | `21.81M` | `0.22M` | `~42 MiB` | `~90 MB` | `~150–200 MB` (1 phần Wikipedia VI) |
| **10M** (`10.62M`) | `212.42M` | `2.15M` | `~409 MiB` | `~890 MB` | `~1.8–2.5 GB` |
| **50M ⭐** (`49.30M`) | `985.92M` (~1B) | `~10M` | **`~1.86 GiB`** *(nén zstd ~1.0 GB)* | **`~4.1 GB`** | **`~8–10 GB`** *(vừa thoải mái trong Kaggle Input)* |
| **100M** (`97.54M`) | `1,950.74M` (~1.95B) | `~20M` | `~3.67 GiB` | `~8.2 GB` | `~16–20 GB` |
| **350M** (`341.89M`) | `6,837.72M` (~6.84B) | `~68M` | `~12.86 GiB` | `~28.7 GB` | `~55–70 GB` |

*(Ghi chú: File `.bin` `1.86 GiB` cho `50M` hoàn toàn nằm gọn trong hạn mức miễn phí của Kaggle Dataset [tối đa hàng chục GB cho Input Dataset read-only], không chiếm 20 GB ổ cứng ghi của `/kaggle/working`).*
