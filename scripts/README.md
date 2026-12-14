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

### Tải đầy đủ bộ ~3.0 GB theo 9 nhóm vào `data_raw/`
```powershell
python scripts/fetch_vn_corpus.py --out-dir data_raw --scale 1.0
```

### Tải riêng hoặc chạy tiếp nếu rớt mạng
```powershell
# Tải tiếp các nhóm còn thiếu mà không ghi đè dữ liệu cũ
python scripts/fetch_vn_corpus.py --out-dir data_raw --groups 05_cong_nghe 07_phap_luat --append
```

## 4. Nối vào Rust Pipeline (M4)

Sau khi có `data_raw/01_*.jsonl` ... `data_raw/09_*.jsonl` (kết hợp bộ seed chuẩn trong `assets/vn_curated_seed.jsonl`):

```powershell
# 1. Huấn luyện tokenizer BPE 16K và kiểm toán Truyện Kiều (đối chiếu bytes/token)
cargo run --release -- train-tok 16384 data_out/vn_bpe_16k.json assets/*.jsonl data_raw/*.jsonl

# 2. Lọc sạch (NFC + chống rác VN + ai_slop + dedup + 0% leakage) và đóng gói .bin + DATA_LEDGER.json
cargo run --release -- prep data_out/vn_bpe_16k.json data_out assets/*.jsonl data_raw/*.jsonl
```
