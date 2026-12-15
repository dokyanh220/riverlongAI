# Hướng dẫn Chạy Huấn luyện trên Kaggle (`River Long`)

Thư mục này chứa Notebook chạy hoàn chỉnh từ `git clone` $\rightarrow$ build Rust CUDA $\rightarrow$ tải & đóng gói dữ liệu $\rightarrow$ huấn luyện (`train`) $\rightarrow$ đánh giá (`eval`) $\rightarrow$ lưu trữ đa phiên:

- **[kaggle_train_10M.ipynb](./kaggle_train_10M.ipynb)** — Runbook idempotent hỗ trợ chọn `PROFILE = "10m"` (M4) hoặc `PROFILE = "50m"` (M5 `50M`, ~5 GB, tự resume qua nhiều phiên).

---

## 1. Thiết lập Kaggle Notebook trước khi chạy
1. Bấm **File $\rightarrow$ Import Notebook** và chọn `kaggle_train_10M.ipynb`.
2. Ở cột **Session options** bên phải:
   - **Accelerator:** Chọn `GPU T4 x2` (hoặc `GPU T4`).
   - **Internet:** Bật **ON** (cần để `git clone`, cài Rust ở phiên 1 và tải dữ liệu Hugging Face).

---

## 2. Thứ tự chạy Cell (Phiên 1 vs Phiên 2+)

### Phiên 1 — Chạy lần đầu từ con số 0
Chạy lần lượt: **`1` $\rightarrow$ `2` $\rightarrow$ `3` $\rightarrow$ `4B.1` $\rightarrow$ `4B.2` $\rightarrow$ `5` $\rightarrow$ `6` $\rightarrow$ `7`**
- **Cell 3 (Build CUDA):** Lần đầu chưa có binary nên sẽ tự cài Rust và biên dịch `burn-cuda` mất **~15–16 phút**. Thấy chữ `Compiling ...` là đang chạy bình thường, không bị treo.
- **Cell 4A:** Phiên 1 chưa có `train.bin` nên Cell 4A sẽ báo chuyển sang Cell 4B — **đây là hành vi bình thường**.
- **Cell 4B.1 (Tải ~3.0 GB dữ liệu 9 nhóm):** Mất khoảng **15–25 phút**. Nếu sau ~20 phút tổng `/tmp/data_raw` đã đạt $\ge 2\text{ GB}$ mà script vẫn đang quét nốt nhóm hiếm, bạn có thể bấm **Stop (■)** rồi chạy thẳng **Cell 4B.2** (Cell 4B.2 đã có sẵn bước tự dọn dòng JSON bị cắt dở).
- **Cell 4B.2 (`train-tok 16K` + `prep`):** Mất **~5–10 phút**, xong sẽ in JSON kiểm toán *Truyện Kiều* và `DATA_LEDGER.json`, đồng thời tự xóa `/tmp/data_raw`.
- **Cell 5 (Train `10M`):** Mất khoảng **2.5–3.5 giờ** cho `6,483` bước (`212.42M` tokens), tự dừng đẹp trước mốc `10.5h`.
- **Cuối phiên:** Chạy Cell `6` (`eval`), Cell `7` (kiểm tra dung lượng `< 19.5 GiB`), rồi bấm **Save Version** (hoặc tạo Kaggle Dataset từ `/kaggle/working/`) để giữ lại `riverlong-cuda`, `data_out/` và `runs/run_10m/`.

### Phiên 2 trở đi — Chạy tiếp (`--resume`) hoặc nâng lên M5 (`50M`)
Gắn Output/Dataset của phiên trước vào mục **Add Input** của Notebook, sau đó chọn **`PROFILE = "50m"`** (ở đầu Cell 1) rồi bấm **Run All**:
- **Bước 3:** Tự tái sử dụng `riverlong-cuda` trong 1 giây. **Lưu ý:** Ở phiên đầu tiên chuyển sang **M5 (`50M`)**, đặt `FORCE_REBUILD = True` (hoặc xóa `/kaggle/working/riverlong-cuda`) 1 lần để biên dịch lại binary mới có **tokenizer tách từng chữ số (`Digits`)** và **15 probes `eval`**.
- **Bước 4:** Tự kiểm tra thư mục `data_out_50m` (tránh dùng nhầm `data_out` của 10M); nếu chưa có sẽ tải ~5.0 GB nguồn người viết thật, lọc stub bài hát, train tokenizer mới và đóng gói `.bin`. Phiên sau sẽ tự `[SKIP]` bước này.
- **Bước 5:** Tự khôi phục `runs/run_50m/` từ `/kaggle/input` và truyền `--resume <LATEST>` để train tiếp `15,044` steps qua ~3–4 phiên Kaggle T4.
- **Bước 6 $\rightarrow$ 7:** Đánh giá 15 probes (`fact` / `math` / `reasoning`) và kiểm tra dung lượng trước khi bấm **Save Version $\rightarrow$ Quick Save**.

---

## 3. Một vài lưu ý thực tế để khỏi bỡ ngỡ
- **Đừng dùng `%%bash` cho lệnh chạy lâu:** Trên Kaggle, `%%bash` gom toàn bộ log đợi cả cell chạy xong mới in (nhìn tưởng bị đứng). Notebook này đã dùng `!` và `subprocess` để in log trực tiếp từng bước.
- **Không cần `pip install datasets` trên Kaggle:** Kaggle đã cài sẵn `datasets` (`4.8+`); chạy `pip install` lại dễ tốn 5–10 phút giải xung đột `pyarrow`/`pandas`.
- **Giới hạn ổ đĩa `/kaggle/working` (`19.5 GiB`):** Dữ liệu thô (`data_raw`) luôn đặt trong `/tmp` và tự xóa sau `prep`; chỉ giữ lại binary `riverlong-cuda` (`~212 MB`), `data_out/` (`~1.2 GB`), và 2 checkpoint gần nhất trong `runs/` (`CheckpointManager` tự dọn bản cũ).
- **Khi nào cần ép build lại binary?** Chỉ khi bạn sửa code Rust trong `src/` hoặc `Cargo.toml` và `git push` lên — lúc đó hãy đặt `FORCE_REBUILD = True` ở Bước 3 (hoặc xóa `/kaggle/working/riverlong-cuda`).
