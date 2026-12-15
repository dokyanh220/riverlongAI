# Scripts Tải Dữ liệu Phụ trợ (`River Long`)

Thư mục này chứa công cụ Python phụ trợ **tách biệt hoàn toàn** khỏi pipeline huấn luyện/inference bằng Rust. Script chỉ làm đúng 1 việc: stream các nguồn dữ liệu tiếng Việt **mở, rõ xuất xứ, do con người viết** về `data_raw/*.jsonl` để nạp cho CLI Rust (`riverlong train-tok` và `riverlong prep`).

## 1. Nguyên tắc dữ liệu
- **Không** tải các tập dữ liệu AI-generated / synthetic SFT (`ShareGPT-vi`, `Alpaca-vi`, `UltraChat-vi`...).
- **Không** tự sinh Q&A để lấp đầy dung lượng: nếu nhóm nào ít dữ liệu người thật (như `06_hoi_thoai`), script giữ nguyên dung lượng thật thu được.
- Ghi nhận đầy đủ xuất xứ từng nhóm vào `data_raw/SOURCES_MANIFEST.json`.

## 2. Cài đặt (tách biệt bằng venv)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r scripts/requirements.txt
```

## 3. Cách sử dụng

### Chạy thử (~30 MB) để kiểm tra mạng và định dạng
```powershell
python scripts/fetch_vn_corpus.py --out-dir data_raw_smoke --scale 0.01 --max-scan-web 50000
```

### Tải bộ ~3.0 GB (M4) hoặc nâng cấp ~5.0 GB (M5 `50M`) vào `data_raw/`
```powershell
# M4 (10M): ~3.0 GB nguồn người viết thật theo 9 nhóm
python scripts/fetch_vn_corpus.py --out-dir data_raw --scale 1.0

# M5 (50M): mở rộng ~5.0 GB 100% nguồn người viết thật (ưu tiên lập luận/lời giải thật qua KW_REASONING, lọc stub bài hát)
python scripts/fetch_vn_corpus.py --out-dir data_raw --scale 1.67 --append
```

### Tải riêng hoặc chạy tiếp nếu rớt mạng
```powershell
# Tải tiếp các nhóm còn thiếu mà không ghi đè dữ liệu cũ
python scripts/fetch_vn_corpus.py --out-dir data_raw --groups 05_cong_nghe 07_phap_luat --append
```

## 4. Nối vào Rust Pipeline (M4 / M5)

Sau khi có `data_raw/*.jsonl` (kết hợp bộ seed chuẩn trong `assets/vn_curated_seed.jsonl`):

```powershell
# 1. Huấn luyện tokenizer BPE 16K và kiểm toán Truyện Kiều (đối chiếu bytes/token)
cargo run --release -- train-tok 16384 data_out/vn_bpe_16k.json assets/*.jsonl data_raw/*.jsonl

# 2. Lọc sạch (NFC + chống rác VN + ai_slop + dedup + 0% leakage) và đóng gói .bin + DATA_LEDGER.json
cargo run --release -- prep data_out/vn_bpe_16k.json data_out assets/*.jsonl data_raw/*.jsonl
```

- **Quy đổi cho M5 (`50M`):** Bộ `~5.0 GB` thô sau khi lọc & đóng gói thường cho ra khoảng `~740M–900M` tokens (`train.bin` `~1.5–1.8 GB`). Nếu muốn model `50M` (`65,536` tok/step) duyệt đúng `1.0 epoch`, đặt `max_steps = train_tokens / 65536` (xem `train_tokens` trong `DATA_LEDGER.json`); giữ mặc định `15,044` steps sẽ chạy `985.92M` tokens (~`1.1–1.3 epochs`, chuẩn Chinchilla `20N`).

## 5. Giải thích nhanh Hàm & Biến Chính
- `fetch_vn_corpus.py`: `GROUP_MB` (hạn mức MB từng nhóm), `KW_REASONING` (nhận diện bài giải thích/chứng minh thật), `WIKI_TRIVIA_RE` (lọc stub danh sách bài hát/album), `GroupWriter.write` (ghi `.jsonl` & in `[progress]` mỗi `50 MB`).
