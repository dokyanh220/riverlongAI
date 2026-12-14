# Đối chiếu Dự án Tham chiếu `Meiiie-LLM` & Phương pháp Phát triển Hợp lý (Ponytail)

**Tài liệu số:** 02 · **Phạm vi:** So sánh toàn diện với mã nguồn tham chiếu `C:\workspace\Meiiie-LLM`, rút trích 8 kỹ thuật thực chiến nên kế thừa, 6 hạng mục phức tạp cần cắt bỏ theo kỷ luật `/ponytail` (YAGNI), và phương pháp học tập + phát triển tối ưu cho người tự xây LLM bằng Rust.  
**Liên kết liên quan:** [PROJECT_PROPOSAL.md](../overview/PROJECT_PROPOSAL.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](./PHOGPT_REFERENCE_AND_LEARNINGS.md) · [TECHNICAL_ARCHITECTURE.md](../architecture/TECHNICAL_ARCHITECTURE.md) · [ROADMAP.md](../overview/ROADMAP.md)

---

## 1. Bức tranh tổng quan: `Meiiie-LLM` là gì và khác gì với `River Long`?

`Meiiie-LLM` (do Neko Core phát hành theo giấy phép Apache 2.0) là một dự án tự huấn luyện LLM tiếng Việt từ con số 0 rất chất lượng trong hệ sinh thái **Python + PyTorch**. Tuy nhiên, vì `Meiiie-LLM` đã tiến hóa qua nhiều chặng nghiên cứu đến mốc `350.99M` tham số (`3.96B`–`5.46B` tokens, triển khai web chat sản phẩm thực tế), codebase của nó hiện có **~100+ file Python/JS/TS** với nhiều kỹ thuật SOTA thử nghiệm năm 2026.

Nếu bạn sao chép nguyên xi toàn bộ độ phức tạp của `Meiiie-LLM` sang Rust ngay từ ngày đầu, bạn sẽ sa lầy vào debug kernel/autograd thay vì học được cốt lõi của Rust ML và Transformer. Tài liệu này phân tách rạch ròi: **cái gì cần học từ `Meiiie-LLM`** và **cái gì phải cắt bỏ thẳng tay theo nguyên tắc Ponytail**.

### Bảng đối chiếu 10 chiều giữa `Meiiie-LLM` và `River Long`

| Chiều so sánh | `Meiiie-LLM` (Tham chiếu Python) | `River Long` (Mục tiêu Rust + Học tập) | Ý nghĩa đối với lộ trình của bạn |
| :--- | :--- | :--- | :--- |
| **Ngôn ngữ & Stack** | Python + PyTorch (`torch.compile`, Triton, FlashAttention SDPA, DDP) | **100% Rust** (`Burn 0.22.1`: `burn-cuda` + `burn-flex` + `tokenizers 1.0`) | PyTorch có sẵn mọi kernel tối ưu; Rust buộc bạn tự hiểu từng phép biến đổi tensor, ownership và vòng đời bộ nhớ. |
| **Kiến trúc Model** | `MeiiieV2` (`48L × 768`, `350.99M`): GQA (12/4), SwiGLU, `SmearGate`, `Canon-4`, `BlockAttnRes`, `Value Residual`, `QK-Norm`, `Engram-65,536`, `logit_softcap=30.0`, `z_loss`, `num_loops`, 0-spike depth growth | **Decoder-Only Transformer tối giản** (`10M -> 50M`): Pre-RMSNorm, RoPE, Causal MHA, SwiGLU, Residual, Weight Tying | Cắt bỏ các module nghiên cứu thử nghiệm ở v1 để đảm bảo mỗi thành phần bạn code bằng Rust đều có thể kiểm chứng đạo hàm 1-1. |
| **Tokenizer** | `VN-BPE-32768-v2` (và `16384` cho bản 60M), NFC + ByteLevel, đạt `4.955 bytes/token` | **Byte-Level BPE `16,384`** (chung cho 10M–100M), NFC + ByteLevel + `ByteFallbackCodec` (`264`) cho unit test | Kế thừa hoàn toàn triết lý thiết kế tokenizer và bộ audit *Truyện Kiều* từ `meiiie/tokenizer_v2.py`. |
| **Data Pipeline** | ~25+ script `build_*.py`, `data_clean.py`, `pack_data.py`, `stream_pack_vn_corpus.py`, `DATA_LEDGER.json`, kế hoạch `LSHBloom` + R2 30TB | **1 module `src/data.rs` thống nhất**: NFC, lọc rác VN, hash-first split trước dedup, exact SHA-256 dedup, `DATA_LEDGER.json`, mmap `.bin` | Kế thừa toàn bộ logic chống rò rỉ dữ liệu & lọc rác tiếng Việt, nhưng bỏ sự phân mảnh hàng chục script SFT/synthetic data. |
| **Optimizer & Precision** | Hybrid `NorMuon` (Newton-Schulz + row-RMS + Cautious WD) + `AdamW`, WSD + EMA, BF16/FP16 + `safe_fp16_step` | **`AdamW` chuẩn + Warmup/Cosine + Global Norm Clipping**, **FP32 baseline trên Kaggle T4** (BF16 khi lên RTX 4090) | Học vững AdamW và ổn định số học trước; để dành `NorMuon` làm bài tập nâng cấp ở Phase 2 sau khi base model chạy thông. |
| **Quy mô & Chi phí** | `60M` (Kaggle) $\rightarrow$ `160M` $\rightarrow$ `351M` (`5.46B` tok, Colab A100-80GB + R2) | **`1M` (CPU debug) $\rightarrow$ `10M` (T4, ~3h, \$0) $\rightarrow$ `50M` (T4 ~35h \$0 hoặc 4090 ~2h \$1–\$2)** | Tỷ suất học tập/chi phí tối ưu: bạn trải nghiệm đủ toàn bộ vòng đời LLM với \$0–\$5 thay vì đốt hàng trăm giờ GPU. |
| **Evaluation** | `eval_vn.py` (`BPC`/`BPB`, surface metrics) + `benchmark_v3.py` (Causal Science 50, Short-Ack 30, Lục Bát 20) + `vn_naturalness_gate.py` | **7 bài test chuẩn hóa**: Overfit 1 batch, Grad Check, Checkpoint Determinism, `BPC`/`BPB`, Probe tiếng Việt cố định, Repetition/Hallucination check | Giữ lại các metric bất biến theo tokenizer (`BPC`/`BPB`) và thói quen soi mẫu chữ thật; bỏ bộ chấm RLVR/naturalness classifier phức tạp ở v1. |
| **Serving & Product** | `meiiie/web_chat/` (Starlette, Uvicorn, SQLite, SSE, Aurora UI) + Cloudflare Workers (`worker/index.ts`) | **1 CLI binary độc lập `riverlong-infer`** (KV-cache + Top-p/Temperature/Repetition Penalty trên stdout) | Mục tiêu của River Long là học kiến trúc & Rust ML, không phải xây sản phẩm web chat. |
| **Độ phức tạp Codebase** | ~100+ file Python/JS/TS phục vụ nhiều stage nghiên cứu (SFT v5–v10, SimPO, RLVR) | **1 Cargo crate (`riverlong`), 10 module `.rs` sạch sẽ, < ~3,000–4,500 LOC** | Đủ nhỏ để một người đọc hiểu 100% từng dòng code mình viết từ đầu đến cuối. |
| **Giá trị học tập (ROI)** | Cao về mặt nghiên cứu LLM post-training & data engineering thực chiến trên PyTorch | **Rất cao về AI Systems + Rust + Nền tảng Pretraining từ số 0** | Kết hợp "tư duy dữ liệu & đánh giá thực dụng" của Meiiie với "kiến trúc tối giản chuẩn Rust" của Ponytail. |

---

## 2. 8 Kỹ thuật thực chiến đáng học & kế thừa từ `Meiiie-LLM`

Đây là những bài học đắt giá mà tác giả `Meiiie-LLM` đã phải trả giá bằng GPU thực tế và được ghi lại trong `meiiie/` và `research/27_*.md`. River Long sẽ **kế thừa trực tiếp** bằng Rust:

1. **Chia tập Train/Eval bằng Hash nội dung TRƯỚC khi Deduplicate (`meiiie/data_clean.py`):**
   - Trong `clean_document`, văn bản sau chuẩn hóa NFC được băm SHA-256 (`doc_hash`), rồi lấy 8 ký tự hex đầu modulo `1000` (`bucket == 0 -> eval`, còn lại `train`). Vì nhãn `train`/`eval` gắn chặt với nội dung chuẩn hóa trước khi gom shard, tập đánh giá tuyệt đối không bao giờ bị lẫn trùng với tập train (`train_eval_overlap = 0`).
2. **Mmap Dataset với Bước nhảy Nguyên tố cùng nhau theo Tỷ lệ Vàng (`meiiie/train.py`):**
   - Thay vì nạp toàn bộ token vào RAM hoặc shuffle mảng chỉ số tốn bộ nhớ, `MemmapPackedDataset` ánh xạ file `.bin` (`uint16`) từ đĩa và chọn bước nhảy `stride ≈ 0.618033 * num_blocks` được chỉnh lẻ sao cho $\gcd(\text{stride}, \text{num\_blocks}) = 1$. Chỉ vài dòng toán học sơ cấp nhưng đảm bảo duyệt đều mọi shard trên toàn bộ corpus mà **0% lặp block trong 1 epoch**.
3. **Bộ lọc rác đặc thù tiếng Việt (`meiiie/data_clean.py`):**
   - Thực tế web Việt chứa rất nhiều rác không thấy ở tài liệu tiếng Anh: truyện convert Trung Quốc (từ khóa `tiên hiệp`, `tu tiên`, `nguyên anh`, `trọng sinh`, `nương tử`, `tại hạ`...), spam nhà cái/cá cược/lô đề, sẹo dịch máy Wikipedia (`( ) là một`), và tỷ lệ dấu thanh tiếng Việt thấp (`vi_chars / non_space < 0.12`). Kế thừa ngay bộ regex & ngưỡng lọc này sang Rust (`regex` / byte scan) sẽ nâng chất lượng corpus lên rõ rệt.
4. **Kiểm toán Tokenizer bằng *Truyện Kiều* & `ByteFallbackCodec` (`meiiie/tokenizer_v2.py`):**
   - Đo tỷ lệ âm tiết bị tách (`kieu_split_syllable_rate`), `bytes/token` trên văn xuôi thật và kiểm tra `decode(encode(s)) == s` (UTF-8 NFC roundtrip) là cách cực kỳ trực quan để phát hiện tokenizer lỗi dấu. Đồng thời, `ByteFallbackCodec` (`vocab=264`, offset byte UTF-8) cho phép chạy unit test Transformer trên CPU trong tích tắc mà không cần chờ train BPE.
5. **Bài học đắt giá về "Mật độ Tri thức (`VN-Edu`)" (`docs/blog_meiiie_350m_from_scratch_vi_en.md`):**
   - Ở Chặng 6A, `Meiiie` nạp `2.001B` token với `64.6% FineWeb2 + 31.3% FinePDFs + 4.1% Wikipedia VI`. Dù `eval_ce` giảm đẹp, điểm hỏi đáp khoa học đời sống giữ nguyên `3/50 (6.0%)` vì tin tức thời sự có mật độ tri thức quá loãng. River Long sẽ rút kinh nghiệm ngay từ đầu: **đẩy tỷ trọng Wikipedia + Wikibooks + tài liệu giải thích/hướng dẫn lên 25–30%** thay vì 4%.
6. **Tách dây chuyền CPU khỏi GPU & Sổ cái `DATA_LEDGER.json` (`research/27_*.md`):**
   - Ở Chặng 6B, `Meiiie` để máy A100 đắt đỏ ngồi chờ `92 phút` chỉ để lọc và đóng gói dữ liệu trên CPU. River Long quy định cứng: **tiền xử lý và đóng gói `.bin` luôn chạy trên CPU/local trước**, sau đó ghi nhật ký SHA-256 + số token vào `DATA_LEDGER.json`; phiên Cloud GPU chỉ việc tải file `.bin` đã nén và chạy 100% tính toán ma trận.
7. **Đo `BPC`/`BPB` bất biến theo Tokenizer & Soi văn bản thật (`meiiie/eval_vn.py`):**
   - `Loss` hay `Perplexity` thay đổi khi bạn đổi `vocab_size` (ví dụ từ 264 byte sang 16K BPE), nhưng **Bits Per Character (`BPC`)** và **Bits Per Byte (`BPB`)** thì so sánh công bằng giữa mọi tokenizer. Kết hợp kiểm tra `utf8_replacement_rate` (phát hiện lỗi vỡ byte tiếng Việt), `repeated_trigram_fraction` và đọc trực tiếp 3–5 mẫu sinh chữ cố định mỗi kỳ đánh giá giúp không bị "ảo giác loss giảm".
8. **Chống sập phiên Cloud bằng Atomic Checkpoint & Pre-step Guard (`meiiie/kaggle_train_60m.py`, `meiiie/optim.py`):**
   - Ghi checkpoint ra `.tmp` rồi mới `std::fs::rename` (atomic trên POSIX) để không bao giờ hỏng checkpoint nếu Kaggle ngắt điện giữa chừng; kiểm tra `global_grad_norm.is_finite()` **trước khi** gọi `optimizer.step()` để một batch dị thường không làm nhiễm `NaN` vào toàn bộ trạng thái AdamW $m, v$; và cài đặt `--max-wall-hours 10.5` để chủ động dừng đẹp trước ngưỡng 12 giờ của Kaggle.

---

## 3. 6 Hạng mục cắt bỏ thẳng tay theo nguyên tắc `/ponytail` (YAGNI)

Để dự án **River Long** đạt mục tiêu *hoàn thành được trên Rust với ngân sách thấp và tối đa hóa kỹ năng cốt lõi*, áp dụng kỷ luật **Ponytail (Ultra)**: những thứ chưa cần cho phiên bản v1 đều bị loại bỏ và ghi chú rõ điều kiện nâng cấp (`ponytail: add when ...`):

1. **Cắt bỏ toàn bộ khối kiến trúc thử nghiệm 2026 của `MeiiieV2` (`SmearGate`, `Canon-4`, `BlockAttnRes`, `Value Residual`, `Engram-65K`, `num_loops`, 0-spike depth growth):**
   - *Lý do:* Mỗi khối này đều đòi hỏi backward pass chuẩn xác và dễ che lấp lỗi logic cơ bản khi tự code trên Burn `0.22`. Một kiến trúc **Pre-RMSNorm + RoPE + Causal MHA + SwiGLU + Weight Tying** đã là chuẩn công nghiệp (tương đồng LLaMA/Qwen base) và đủ khó để làm chủ trong Rust.
   - *`ponytail:`* Bắt đầu từ Transformer thuần chuẩn LLaMA; chỉ thử nghiệm `QK-Norm` hoặc `GQA` ở Phase 2 nếu train 50M–100M bị spike attention logit hoặc nghẽn KV-cache.
2. **Cắt bỏ `NorMuon` + `WSD` + `EMA` + `logit_softcap` + `z_loss` ở v1:**
   - *Lý do:* `NorMuon` đòi hỏi vòng lặp 5-step Newton-Schulz orthogonalization trên ma trận 2D (tốt cho tốc độ hội tụ ở mô hình lớn nhưng khó debug hơn `AdamW` tích hợp sẵn của Burn). Tương tự, `Warmup + Cosine` đơn giản hơn `WSD + EMA cooldown` khi bạn mới kiểm chứng pipeline lần đầu.
   - *`ponytail:`* Dùng `AdamW` + `CosineAnnealingLrScheduler` tích hợp sẵn trong Burn `0.22`; chỉ tự viết `NorMuon` như một bài tập nghiên cứu nâng cao sau khi mốc `10M` và `50M` đã hội tụ sạch sẽ.
3. **Cắt bỏ toàn bộ SFT v5–v10, SimPO hard-negative mining, RLVR (`Dr.GRPO`) và `prosody.py`:**
   - *Lý do:* Một mô hình `10M`–`50M` chưa xong pretraining thì không nên nhảy vào SFT/RLVR; trong `Meiiie-LLM`, riêng phần post-training chiếm hơn 60% số lượng file code. Mục tiêu của River Long là **Pretraining Causal LM & Standalone Inference**.
4. **Cắt bỏ `LSHBloom` + Cloudflare R2 + Kho 30TB ở quy mô dưới 2 tỷ token:**
   - *Lý do:* `1B` tokens (mốc `50M`) ở dạng `uint16` thô chỉ nặng **`~2.0 GB`** (nén `zstd` còn `~0.9–1.2 GB`). Một bảng `HashSet<[u8; 32]>` trong RAM (khoảng 100–200 MB cho vài triệu văn bản) đủ khử trùng lặp chính xác mà không cần `LSHBloom` hay object storage trả phí.
   - *`ponytail:`* Dùng exact SHA-256 `HashSet` + local/Kaggle Dataset cho $\le 2\text{B}$ tokens; nâng cấp lên MinHash LSH / `LSHBloom` khi corpus vượt mốc `5M+` văn bản.
5. **Cắt bỏ Web Chat UI (`Aurora`), SQLite history, SSE server (`tokio`) và Cloudflare Workers:**
   - *Lý do:* Giao diện web đẹp không giúp mô hình học tiếng Việt tốt hơn và kéo theo `tokio`/HTTP/HTML/JS nằm ngoài mục tiêu rèn kỹ năng Rust + LLM. Một CLI binary `riverlong-infer` xuất chữ theo thời gian thực ra terminal là đủ và sạch nhất.
6. **Cắt bỏ kiến trúc đa crate (Multi-crate Cargo workspace) ở Ngày 1:**
   - *Lý do:* Tách 4–10 crate ngay từ đầu sinh ra boilerplate `Cargo.toml`, feature-flag wiring và lỗi orphan trait trong Rust mà chẳng giải quyết bài toán thực nào khi codebase chỉ có ~3,500 dòng.
   - *`ponytail:`* Dùng **1 Cargo crate (`riverlong`) với 10 module cô lập trong `src/`** theo đồ thị phụ thuộc một chiều (DAG); chỉ tách thành multi-crate workspace khi thời gian compile tăng quá mức hoặc có nhu cầu phát hành crate `riverlong-core` độc lập.

---

## 4. Phương pháp Phát triển Hợp lý cho Người Tự học Rust + LLM

Thay vì viết toàn bộ 10 module rồi mới bấm biên dịch và chạy ở tuần cuối (rất dễ nản vì kẹt lỗi shape/autograd/OOM cùng lúc), bạn nên phát triển theo **Vòng lặp Lát cắt dọc Ponytail (Vertical-Slice Loop)**:

### Nguyên tắc 1: Mỗi tuần phải có một lát cắt chạy được từ đầu đến cuối
- **Tuần 1:** `main` chạy được `burn-cuda` nhân ma trận + backward trên Kaggle T4 (`M0`).
- **Tuần 2:** Có tokenizer `16K` + file `train.bin` nhỏ và kiểm chứng được decode UTF-8 NFC không lỗi (`M1`).
- **Tuần 3:** Model `1M` trên CPU chạy overfit 1 micro-batch xuống `loss < 0.05` (`M2`).
- **Tuần 4:** Vòng lặp training đầy đủ lưu/khôi phục checkpoint khớp nhau tuyệt đối (`M3`).
- Chỉ khi **tất cả các chốt kiểm định nhỏ đều xanh**, mới mở khóa chạy `10M` (`M4`) và `50M` (`M5`).

### Nguyên tắc 2: CPU-First (`burn-flex`), GPU-Second (`burn-cuda`)
Mọi lỗi logic (lệch chiều tensor `x`/`y`, causal mask ngược dấu, weight tying không cập nhật gradient, `grad_accum` quên chia tỷ lệ loss) đều **tái hiện được trên CPU ở kích thước `1M` (`~5 giây/test`)**. Tuyệt đối không dùng GPU Kaggle T4 quý giá (30h/tuần) để debug lỗi logic Rust.

### Nguyên tắc 3: Ghi "Nhật ký Thất bại Trung thực" giống Neko Core
Điểm sáng nhất của `Meiiie-LLM` không phải là code đẹp, mà là thói quen soi tận mắt văn bản sinh ra và viết post-mortem trung thực khi thất bại. Với mỗi lần chạy ở mốc `10M` và `50M`, hãy lưu lại một log ngắn:
- `train_loss`, `eval_loss`, `BPC/BPB`, `grad_norm`.
- 5 câu mẫu do model tự hoàn thành ở step `1k`, `5k`, `15k` — chỉ ra lỗi lặp từ, lỗi dấu thanh, lỗi bịa sự kiện để điều chỉnh dữ liệu chứ không tự an ủi bằng biểu đồ loss đi xuống.

### Nguyên tắc 4: Quản lý "Sổ nợ Ponytail (`ponytail:`)" cho Phase 2
Những ý tưởng hay học từ `Meiiie-LLM` nhưng bị cắt ở v1 không bị vứt bỏ mà được ghi thành comment `// ponytail: ...` đúng vị trí nâng cấp trong code (ví dụ: `// ponytail: vanilla MHA; switch to GQA if KV-cache bottlenecks at >=100M`, `// ponytail: AdamW baseline; experiment with NorMuon after 50M convergence`). Khi đã làm chủ xong bản gốc `50M`, bạn mở sổ nợ này ra để chọn bài học tiếp theo một cách có hệ thống.

---

## 5. Cập nhật từ các commit mới của `Meiiie-LLM` (`Meiiie Ngo 1.2` & `Living Riemannian Intelligence`, 12/2026)

Trong đợt cập nhật ngày **11–13/12/2026** (từ `59881a2` đến `d7ee6e8`), `Meiiie-LLM` đã hoàn thiện mốc **Meiiie Ngo 1.2 (`991.05M`, `25.01B` tokens)**, mở rộng sang nghiên cứu **Meiiie 2 (v5)** với **4 bài báo A*** (*ElastoCanon*, *Woodbury-PL & Sleep Consolidation*, *LOSRA*, *Living Riemannian Intelligence*) và đóng gói API **`DigLoRASession`** (`meiiie/dig_lora.py`, `meiiie/dig_woodbury.py`).

Dưới đây là phần chắt lọc theo kỷ luật `/ponytail`: **cái gì áp dụng ngay ở M4–M6** và **cái gì để dành cho Phase 2+**.

### A. Những điểm nên học và áp dụng ngay (M4–M6)

1. **Ưu tiên 100% văn bản người viết thật thay vì AI-SFT (`LOSRA-Zero`, commit `aa7f75b`, `b6f72b5`):**
   - `Meiiie-LLM` đã xóa bỏ toàn bộ 250 seed tự sinh bằng AI (`pragmatic_nghi_seeds_vi_v1.jsonl`) để chuyển sang hội thoại văn học và văn bản tiếng Việt nguyên bản do người viết thật, vì dữ liệu AI-SFT tạo ra giọng văn khuôn sáo và làm lệch phân phối tự nhiên.
   - *Áp dụng cho River Long (M4–M5):* Khi gom dữ liệu lớn (`~900 MB` cho M4 và mở rộng ở M5), ưu tiên tuyệt đối nguồn người viết thật (Wikipedia VI, Wikibooks, FineWeb-2 `vie_Latn`, văn học/báo chí/hội thoại thật) và giữ bộ lọc chống khuôn sáo dịch máy/AI đã cài trong [src/data.rs](../../src/data.rs).
2. **Bỏ Domain Tags nhân tạo & chống lặp N-gram khi inference (`d974f28`, `894e438`):**
   - `Meiiie v5` bỏ hoàn toàn domain tags nhồi vào text vì dễ gây phụ thuộc giả tạo; đồng thời bổ sung **sliding repetition penalty + cross-turn 4-gram anti-echo damper** ở lớp serving.
   - *Áp dụng cho River Long (M6):* Khi viết `src/infer.rs` và `riverlong-infer`, áp dụng `min_p` / `top_p` + sliding repetition penalty (và kiểm tra 4-gram lặp) để giảm hẳn lỗi lặp vòng ở model nhỏ `10M`–`50M`.
3. **Kiểm thử phản chứng & báo cáo trung thực giới hạn (`b7eb7a7`, `334123d`, `7539081`):**
   - `Meiiie-LLM` tách riêng bộ test kiểm tra rò rỉ dữ liệu, test phản chứng (order-swap, mutation tests, kiểm tra tính nhất quán số liệu báo cáo) và công bố thẳng các điểm model 1B còn yếu (`VMLU 23.9%`, NLI prior bias).
   - *Áp dụng cho River Long (M4–M5):* Giữ nguyên kỷ luật chạy test xác định (`determinism`, `train_eval_overlap == 0`, `overfit`, `grad_check`) sau mỗi thay đổi và ghi nhận trung thực cả lỗi sai của model `10M`/`50M` trong log đánh giá.
4. **Chuẩn đối chiếu mật độ tokenizer tiếng Việt (`README.md`):**
   - `Meiiie Ngo 1.2` đạt **`5.15 bytes/token`** (`194.2 tok/1KB`) với bộ tokenizer tiếng Việt chuẩn.
   - *Áp dụng cho River Long (M4):* Khi train `vn_bpe_16k.json`, dùng `audit-tok` trên *Truyện Kiều* và corpus M4 để theo dõi chỉ số `bytes/token` và `kieu_split_syllable_rate` làm mốc đối chiếu trực tiếp.

### B. Những hạng mục nghiên cứu frontier tiếp tục cắt bỏ ở v1 (để dành Phase 2+)

Theo nguyên tắc YAGNI, các đột phá mới nhất trong đợt commit 12/2026 của `Meiiie-LLM` **không đưa vào `River Long` v1 (`M4`–`M6`)**:
- **Backbone lai & ngoại suy 32K (`ElastoCanon`, `S4 + R59 Init`, `NoPE-DiffAttn`, `Layer-0 Induction Anchor`, `FineMoE + MTP-3`, fused Triton kernels):** Rất mạnh cho context 32K và mô hình lớn trên A100/Blackwell, nhưng quá phức tạp để tự duy trì autograd trong Burn ở giai đoạn học pretraining `10M`–`50M`.
- **Học liên tục không quên & bảo toàn văn phong (`Woodbury-PL`, `BiDir-REM`, `SHY/SESR`, `LOSRA`, `Dig-Woodbury` / `DigLoRASession`):** Giải bài toán cập nhật tri thức và fine-tune trên model 1B–27B đã pretrain xong; River Long hiện mới ở giai đoạn **pretraining từ đầu**.
- **Hệ thống serving đa luồng GPU (`24-slot CUDA-Graph continuous-batching server`):** Nằm ngoài phạm vi CLI inference độc lập (`M6`).

*`ponytail:`* Chỉ mở lại các hướng trên như bài tập nghiên cứu độc lập sau khi `River Long` hoàn tất **M4 (`10M`)**, **M5 (`50M`)** và **M6 (`riverlong-infer`)** ổn định.
