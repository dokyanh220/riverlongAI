# Hướng dẫn Chạy Huấn luyện trên Kaggle (`River Long`)

Thư mục này chứa Notebook chạy hoàn chỉnh từ `git clone` $\rightarrow$ build Rust CUDA $\rightarrow$ tải & đóng gói dữ liệu $\rightarrow$ huấn luyện (`train`) $\rightarrow$ đánh giá (`eval`) $\rightarrow$ lưu trữ đa phiên:

- **[kaggle_train_10M.ipynb](./kaggle_train_10M.ipynb)** — Runbook cho M4 (`10M`, `configs/10m_kaggle_t4.toml`) và có thể đổi config để chạy M5 (`50M`, `configs/50m_starter.toml`).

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
Gắn Output/Dataset của phiên trước vào mục **Add Input** của Notebook, sau đó chạy:
- **`1` $\rightarrow$ `2` $\rightarrow$ `3`:** Cell 3 tự tìm thấy `riverlong-cuda` trong `/kaggle/input` và copy trong **1 giây** (không cần cài Rust hay chờ build lại 16 phút).
- **`4A`:** Tự tìm thấy `train.bin` trong `/kaggle/input` và symlink sang `/tmp/riverlong/data_out`. **Bỏ qua Cell 4B!** *(Không bấm Run All ở Phiên 2+ nếu không muốn chạy lại 4B).*
- **`5`:** Tự động khôi phục `runs/run_10m/` từ `/kaggle/input` và truyền `--resume <LATEST>` để train tiếp đúng bước đang dở. *(Muốn chuyển sang M5, đổi `CONFIG = "configs/50m_starter.toml"` và `RUN_NAME = "run_50m"` ở đầu Cell 5).*
- **`6` $\rightarrow$ `7`:** Đánh giá và lưu lại cho phiên kế tiếp.

---

## 3. Một vài lưu ý thực tế để khỏi bỡ ngỡ
- **Đừng dùng `%%bash` cho lệnh chạy lâu:** Trên Kaggle, `%%bash` gom toàn bộ log đợi cả cell chạy xong mới in (nhìn tưởng bị đứng). Notebook này đã dùng `!` và `subprocess` để in log trực tiếp từng bước.
- **Không cần `pip install datasets` trên Kaggle:** Kaggle đã cài sẵn `datasets` (`4.8+`); chạy `pip install` lại dễ tốn 5–10 phút giải xung đột `pyarrow`/`pandas`.
- **Giới hạn ổ đĩa `/kaggle/working` (`19.5 GiB`):** Dữ liệu thô (`data_raw`) luôn đặt trong `/tmp` và tự xóa sau `prep`; chỉ giữ lại binary `riverlong-cuda` (`~212 MB`), `data_out/` (`~1.2 GB`), và 2 checkpoint gần nhất trong `runs/` (`CheckpointManager` tự dọn bản cũ).
- **Khi nào cần ép build lại binary?** Chỉ khi bạn sửa code Rust trong `src/` hoặc `Cargo.toml` và `git push` lên — lúc đó hãy xóa `/kaggle/working/riverlong-cuda` trước khi chạy Cell 3.
