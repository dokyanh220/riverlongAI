# MODEL DESIGN: Kiến trúc Decoder-Only Transformer & Toán học Quy mô

**Tài liệu số:** 04 · **Phạm vi:** Giải thích toán học và luồng tensor của 9 thành phần Decoder-Only Transformer, công thức tính chính xác tổng tham số, dung lượng weights, VRAM, RAM, FLOPs và thời gian huấn luyện trên 5 quy mô (`1M`, `10M`, `50M`, `100M`, `350M`).  
**Liên kết liên quan:** [TECHNICAL_ARCHITECTURE.md](../architecture/TECHNICAL_ARCHITECTURE.md) · [DATASET_STRATEGY.md](../data/DATASET_STRATEGY.md) · [TRAINING_STRATEGY.md](../training/TRAINING_STRATEGY.md) · [PHOGPT_REFERENCE_AND_LEARNINGS.md](../overview/PHOGPT_REFERENCE_AND_LEARNINGS.md)

---

## 1. Kiến trúc Decoder-Only Transformer Tối giản cho Model Nhỏ

Thay vì dùng cấu trúc GPT-2 cổ điển (Post-LayerNorm + Learned Positional Embedding + GELU MLP) hay các block phức tạp năm 2026 (`Engram`, `Canon-4`, `BlockAttnRes` của `MeiiieV2`), **River Long** chọn kiến trúc **Pre-RMSNorm Decoder-Only Transformer** chuẩn hiện đại (tương đồng xương sống LLaMA/Qwen base). Thiết kế này đạt tỷ lệ hiệu năng/độ đơn giản tối ưu và loại bỏ bias trong mọi lớp Linear.

### Sơ đồ Luồng Dữ liệu (Forward Pass)

```mermaid
flowchart TD
    IDS["Input Token IDs: [B, S]"] --> EMB["Token Embedding E: [B, S, d]"]
    EMB --> BLK_IN["Block l = 1..L Input h_l: [B, S, d]"]

    subgraph Layer["Transformer Block x L"]
        BLK_IN --> RN1["Pre-RMSNorm 1: [B, S, d]"]
        RN1 --> QKV["Linear Q, K, V (no bias): [B, h, S, d_k]"]
        QKV --> ROPE["Apply RoPE to Q, K (0 learnable params)"]
        ROPE --> ATTN["Causal Masked MHA: [B, h, S, d_k] -> [B, S, d]"]
        ATTN --> OP["Output Proj W_o (no bias): [B, S, d]"]
        OP --> ADD1["Residual Add: h + Attn(Norm(h))"]
        BLK_IN --> ADD1

        ADD1 --> RN2["Pre-RMSNorm 2: [B, S, d]"]
        RN2 --> SWI["SwiGLU: (SiLU(x W_gate) * (x W_up)) W_down"]
        SWI --> ADD2["Residual Add: h' + FFN(Norm(h'))"]
        ADD1 --> ADD2
    end

    ADD2 --> FRN["Final RMSNorm: [B, S, d]"]
    FRN --> HEAD["Tied LM Head (x @ E^T): [B, S, V]"]
```

---

## 2. Phân tích Toán học & Luồng Tensor của 9 Thành phần

Ký hiệu: $B$ = micro-batch size, $S$ = context length, $d$ = hidden dimension (`d_model`), $h$ = số attention heads, $d_k = d / h$ (bắt buộc là số chẵn cho RoPE), $d_{ff}$ = feed-forward hidden dimension, $V$ = vocabulary size, $L$ = số Transformer layers.

### 1) Token Embedding
- **Toán học:** Ma trận bảng tra cứu $E \in \mathbb{R}^{V \times d}$. Với chuỗi đầu vào $\mathbf{x} = (x_1, \dots, x_S) \in \{0, \dots, V-1\}^S$:
  $$H^{(0)}_{b, t, :} = E[x_{b, t}, :] \in \mathbb{R}^d$$
- **Luồng tensor:** `[B, S]` (kiểu `Int`) $\rightarrow$ `[B, S, d]` (kiểu `Float`).
- **Vai trò:** Ánh xạ token ID rời rạc thành vector liên tục giàu ngữ nghĩa trong không gian $d$ chiều. Số tham số: $V \cdot d$.

### 2) Positional Encoding: Chọn **RoPE** (thay cho Learned / Sinusoidal PE)
- **Vì sao chọn RoPE thay vì Learned Positional Embedding (GPT-2)?** Learned PE tốn thêm $S \cdot d$ tham số và cố định cứng ở độ dài $S$ khi train; RoPE mã hóa **vị trí tương đối** trực tiếp vào phép nhân vô hướng $Q K^T$ bằng phép quay không gian 2D trên từng cặp chiều $(2i, 2i+1)$, **tốn 0 tham số học** và tổng quát hóa độ dài tốt hơn.
- **Toán học:** Với góc tần số $\theta_i = 10000^{-2i / d_k}$ ($i = 0, \dots, d_k/2 - 1$) và vị trí $m \in [0, S-1]$, từng cặp $(u_1, u_2)$ của vector $q$ hoặc $k$ tại chiều $(i, i + d_k/2)$ được quay theo góc $m \theta_i$:
  $$\begin{pmatrix} u'_1 \\ u'_2 \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} u_1 \\ u_2 \end{pmatrix}$$
- **Luồng tensor:** Áp dụng trực tiếp lên $Q, K$ dạng `[B, h, S, d_k]`. Bảng $\cos, \sin$ dạng `[S, d_k/2]` được tính sẵn 1 lần khi khởi tạo model (không có gradient).

### 3) Causal Self-Attention
- **Toán học:** Ngăn token tại vị trí $t$ nhìn thấy thông tin từ các token tương lai $j > t$:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M_{\text{causal}}\right) V$$
  Trong đó ma trận mặt nạ nhân quả $M_{\text{causal}} \in \mathbb{R}^{S \times S}$ có $M_{t,j} = 0$ nếu $j \le t$ và $M_{t,j} = -\infty$ (trong thực tế cài đặt dùng `-1e9` hoặc `f32::NEG_INFINITY` masked fill) nếu $j > t$.
- **Luồng tensor:** $Q K^T$ tạo ma trận điểm chú ý `[B, h, S, S]`. Đây chính là nguồn gốc độ phức tạp bộ nhớ và tính toán bậc hai $O(S^2)$ khiến $S \ge 4096$ không khả thi nếu thiếu FlashAttention.

### 4) Multi-Head Attention (MHA) — Vì sao chọn MHA thay vì GQA cho $\le 100\text{M}$?
- **Toán học:** Chiếu đầu vào chuẩn hóa $\tilde{H} \in \mathbb{R}^{B \times S \times d}$ qua 3 ma trận không bias $W_Q, W_K, W_V \in \mathbb{R}^{d \times d}$, tách thành $h$ đầu song song ($d_k = d/h$), ghép lại và chiếu đầu ra qua $W_O \in \mathbb{R}^{d \times d}$:
  $$\text{MHA}(\tilde{H}) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O$$
- **Lý do cho model nhỏ:** GQA (Grouped-Query Attention) nén KV-cache khi model lớn ($1\text{B}+$ hoặc context dài). Ở mốc `10M`–`50M` ($d \le 512$, $S=512$), KV-cache toàn bộ chuỗi chỉ vài MB; dùng **MHA chuẩn** giữ nguyên công suất biểu diễn của từng head và đơn giản hóa code (không cần `repeat_kv` khi chưa có FlashAttention GQA kernel riêng). *(`ponytail:` nâng cấp lên GQA khi scale lên $\ge 100\text{M}$ hoặc $S \ge 2048$).*
- **Tham số mỗi layer:** $4 d^2$.

### 5) Feed Forward Network: Chọn **SwiGLU** (thay cho GELU MLP)
- **Toán học:** Dùng 3 ma trận tuyến tính không bias $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{ff}}$ và $W_{\text{down}} \in \mathbb{R}^{d_{ff} \times d}$:
  $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}, \quad \text{SiLU}(z) = z \cdot \sigma(z)$$
- **Lý do & Quy tắc chọn $d_{ff}$:** SwiGLU ổn định và hội tụ loss tốt hơn GELU 2-lớp ở cùng ngân sách tham số. Để cân bằng tổng tham số ($3 d \cdot d_{ff} \approx 2 d \cdot 4d$), $d_{ff}$ chuẩn lấy $\approx \frac{8}{3} d$ (khoảng $2.67 d$–$3.0 d$) và **làm tròn bội số của 64 hoặc 128** để tối ưu Tensor Core / alignment trên CUDA.
- **Tham số mỗi layer:** $3 d \cdot d_{ff}$.

### 6) Residual Connection (Kết nối thặng dư)
- **Toán học (Pre-Norm Residual):**
  $$H' = H + \text{MHA}(\text{RMSNorm}_1(H)), \qquad H_{\text{out}} = H' + \text{SwiGLU}(\text{RMSNorm}_2(H'))$$
- **Vai trò & Khởi tạo:** Tạo "đường cao tốc" cho gradient truyền thẳng từ lớp cuối về lớp đầu trong backpropagation mà không bị triệt tiêu (vanishing gradient). Để tránh phương sai tín hiệu cộng dồn tăng theo chiều sâu $L$, hai ma trận đầu ra của mỗi nhánh residual ($W_O$ và $W_{\text{down}}$) được khởi tạo với độ lệch chuẩn thu nhỏ $\sigma = \frac{0.02}{\sqrt{2L}}$ (chuẩn GPT-2/LLaMA).

### 7) Normalization: Chọn **Pre-RMSNorm** (thay cho LayerNorm)
- **Toán học:** Không trừ trung bình $\mu$, không có tham số dịch `bias`, chỉ chia cho căn bậc hai trung bình bình phương (RMS) và nhân với vector scale học được $\gamma \in \mathbb{R}^d$ (khởi tạo bằng `1.0`):
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma, \quad \epsilon = 10^{-6}$$
- **Lý do:** Đặt **Pre-Norm** (trước Attention và FFN, cộng thêm 1 Final RMSNorm trước LM Head) giúp huấn luyện ổn định không cần warmup quá dài như Post-Norm; bỏ phép tính mean và bias giảm chi phí truy xuất bộ nhớ (memory-bound ops) trên GPU so với LayerNorm.
- **Tham số:** $2d$ mỗi block + $d$ ở Final RMSNorm.

### 8) Language Modeling Head (LM Head)
- **Toán học:** Chiếu biểu diễn ẩn cuối $\tilde{H}^{(L)} \in \mathbb{R}^{B \times S \times d}$ sang không gian từ vựng để tạo logits chưa chuẩn hóa:
  $$Z = \tilde{H}^{(L)} W_{\text{lm}} \in \mathbb{R}^{B \times S \times V}$$
- **Luồng tensor:** `[B, S, d]` $\rightarrow$ `[B, S, V]`.

### 9) Weight Tying ($W_{\text{lm}} = E^T$)
- **Toán học:** Chia sẻ trực tiếp ma trận trọng số giữa Token Embedding $E \in \mathbb{R}^{V \times d}$ và LM Head $W_{\text{lm}} = E^T \in \mathbb{R}^{d \times V}$.
- **Tác động cực lớn lên model nhỏ:** Với `V = 16,384, d = 512`, một ma trận embedding nặng `8,388,608` tham số (~32 MiB FP32). Không có Weight Tying, riêng đầu-cuối đã tốn gần `16.78M` tham số (~30% ngân sách model 50M!). Gắn Weight Tying vừa tiết kiệm VRAM/tham số, vừa tạo ràng buộc hình học nhất quán giữa token đầu vào và dự đoán đầu ra.
- **Cách cài đặt tường minh trên Burn `0.22.1`:** Vì Burn không tự tie weights qua config, trong `forward()` của model ta không khai báo `nn::Linear` cho LM Head, mà lấy trực tiếp tensor trọng số từ `self.tok_emb.weight.val()` (chuyển vị từ `[V, d]` thành `[d, V]`) rồi nhân ma trận với hidden state đã qua Final RMSNorm.

### 10) Đối chiếu Kiến trúc: `River Long` vs `PhoGPT-4B (MPT)`

| Thành phần | `River Long` (Đề xuất hiện tại) | `PhoGPT-4B` (`MPT` / VinAI 2023) | Lý do giữ kiến trúc `River Long` |
| :--- | :--- | :--- | :--- |
| **Position Encoding** | **RoPE** (quay 2D trên $Q, K$, 0 params) | **ALiBi** (cộng độ lệch tuyến tính vào attention) | RoPE chuẩn hóa tốt hơn ở phần lớn kiến trúc LLM hiện đại (`LLaMA`/`Qwen`) và dễ tích hợp KV-cache từng bước. |
| **Normalization** | **Pre-RMSNorm** (không mean, không bias) | **LayerNorm** (`MPT`) | RMSNorm bỏ phép tính mean và bias nên giảm memory-bound ops trên GPU. |
| **FFN** | **SwiGLU** ($3 d \cdot d_{ff}$) | **GELU MLP** 2 lớp ($2 d \cdot 4d$) | SwiGLU hội tụ loss tốt hơn ở cùng ngân sách tham số. |
| **Attention & Context** | Causal MHA thuần Burn ($S = 512\text{–}1,024$) | **FlashAttention** Triton ($S = 8,192$) | Ở $S \le 1,024$, Causal MHA chuẩn đủ nhanh và không cần duy trì kernel Triton ngoài Burn (`ponytail`). |
| **Tokenizer (`V`)** | Byte-Level BPE **`16,384`** | Byte-Level BPE **`20,480`** | Cùng hướng tối ưu cho âm tiết tiếng Việt (`PhoGPT` đạt `5.15 B/tok`); `16K` tiết kiệm tham số Embedding cho model `10M–50M`. |

---

## 3. Công thức Tính Chính xác Parameters, VRAM, RAM và Thời gian Training

### 3.1. Công thức đóng tính tổng Parameters
Với kiến trúc trên (**không bias, RoPE 0 tham số, Weight Tying**):
$$N_{\text{emb}} = V \cdot d$$
$$N_{\text{layer}} = \underbrace{4 d^2}_{W_Q, W_K, W_V, W_O} + \underbrace{3 d \cdot d_{ff}}_{W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}} + \underbrace{2 d}_{\text{RMSNorm}_1, \text{RMSNorm}_2}$$
$$N_{\text{non-emb}} = L \cdot N_{\text{layer}} + \underbrace{d}_{\text{Final RMSNorm}}$$
$$N_{\text{total (tied)}} = N_{\text{emb}} + N_{\text{non-emb}} = V d + L(4d^2 + 3 d \cdot d_{ff} + 2d) + d$$
*(Nếu không dùng Weight Tying: $N_{\text{untied}} = N_{\text{total}} + V d$).*

### 3.2. Phương pháp & Giả định Tính toán Bộ nhớ (VRAM & Host RAM)
Mọi con số VRAM bên dưới đều tính theo đơn vị nhị phân chuẩn ($1\text{ MiB} = 2^{20}$ bytes, $1\text{ GiB} = 2^{30}$ bytes) với **giả định bảo thủ** (chưa bật Activation Checkpointing và chưa có FlashAttention):

1. **Dung lượng Weights (Inference / Checkpoint trọng số):**
   - $\text{Size}_{\text{FP32}} = 4 N_{\text{total}}$ bytes
   - $\text{Size}_{\text{FP16}} = 2 N_{\text{total}}$ bytes
2. **VRAM Tĩnh khi Training (Weights + Gradients + AdamW States):**
   - **Pure FP32 (Baseline trên T4):** $16 N_{\text{total}}$ bytes $= 4N$ (weights) $+ 4N$ (grads) $+ 4N$ (AdamW $m$) $+ 4N$ (AdamW $v$).
   - **Mixed Precision (AMP với Master Weights FP32):** $18 N_{\text{total}}$ bytes $= 4N$ (master FP32) $+ 2N$ (compute weights) $+ 2N$ (compute grads) $+ 2N$ (FP32 grad buffer) $+ 8N$ (AdamW $m, v$ FP32).
3. **VRAM Kích hoạt (Activations per Micro-Batch $B$):**
   - Mỗi layer phải giữ tensor trung gian trên autodiff tape để tính backward:
     - Đầu vào Norm1 ($B S d$), $Q, K, V$ ($3 B S d$), Attention output ($B S d$), Norm2 ($B S d$), và các nhánh SwiGLU + RoPE buffer ($\approx 2 B S d + 4 B S d_{ff}$) $\Rightarrow$ tổng bảo thủ $\approx B S (8d + 4d_{ff})$ phần tử/layer.
     - Ma trận Attention scores & Softmax probs: $2 B h S^2$ phần tử/layer.
   - Cộng thêm Logits + Cross-Entropy loss buffer (luôn giữ ở FP32 để ổn định `logsumexp`): $2 B S V \times 4$ bytes.
   - Tổng $\text{VRAM}_{\text{act}} = \big(L \cdot [B S (8d + 4d_{ff}) + 2 B h S^2] \times b_{\text{act}} + 8 B S V\big)$ bytes ($b_{\text{act}} = 4$ với FP32, $2$ với FP16/BF16).
4. **CUDA Runtime & Allocator Overhead:** Cộng cố định **`+1.20 GiB`** cho CUDA driver context, CubeCL JIT kernel cache và phân mảnh bộ nhớ.
5. **Host RAM tối thiểu:** $2.5\text{ GB}$ (OS + Rust binary) $+ 2 \times \text{Static}_{\text{FP32}}$ (khi serialize/save checkpoint trên CPU) + page cache cho `mmap` file `.bin` (đề xuất $\ge 16\text{ GB}$ cho 1M–100M và $\ge 26\text{ GB}$ cho 350M).

### 3.3. Phương pháp & Giả định Tính toán Compute (FLOPs & Thời gian GPU)
1. **Số lượng Tokens phù hợp:** Áp dụng định luật mở rộng **Chinchilla Compute-Optimal**:
   $$D_{\text{tokens}} = 20 \times N_{\text{total}}$$
2. **FLOPs trên mỗi token (Forward + Backward):**
   - Forward qua các phép nhân ma trận tuyến tính + attention dense: $\approx 2 N_{\text{total}} + 4 L S d$.
   - Backward tốn gấp 2 lần Forward $\Rightarrow$ **Tổng Training FLOPs/token** $= 6 N_{\text{total}} + 12 L S d$.
3. **Hiệu suất thực tế GPU (Effective TFLOPS = Peak TFLOPS × MFU):**
   Thay vì lấy số lý thuyết trên giấy (MFU 100%), tính theo **MFU thực tế bảo thủ** của Burn/CubeCL cho các mô hình nhỏ-trung bình:
   - **NVIDIA T4 (`sm_75`, 16 GiB):** Peak FP32 = `8.1 TFLOPS` $\rightarrow$ thực tế ở `1M` bị kernel-launch bound (MFU 5–10% $\approx 0.4$–$0.8$ TFLOPS); ở `10M` bị bandwidth bound (MFU 15–25% $\approx 1.22$–$2.03$ TFLOPS); ở `50M+` tính toán đặc hơn (MFU **30–35% = `2.43`–`2.835 TFLOPS`**). Nếu chạy **T4 FP16 Tensor Core** (Peak `65 TFLOPS`, cần tự viết `DynamicLossScaler`): lấy MFU **20% = `13.0 TFLOPS`** (và 10–15% ở `10M`).
   - **RTX 3090 (`sm_86`, 24 GiB):** Peak BF16 (tích lũy FP32) = `71 TFLOPS`, MFU 30% = **`21.3 TFLOPS`**.
   - **NVIDIA L4 (`sm_89`, 24 GiB):** Peak BF16 Dense = `121 TFLOPS`, MFU 30% = **`36.3 TFLOPS`**.
   - **RTX 4090 (`sm_89`, 24 GiB):** Peak BF16 (tích lũy FP32) = `165 TFLOPS`, MFU 30% = **`49.5 TFLOPS`**.
   - **NVIDIA A100 80GB (`sm_80`):** Peak BF16 = `312 TFLOPS`, MFU 35% = **`109.2 TFLOPS`**.

---

## 4. Bảng Thông số Chính xác cho 5 Quy mô Model

### 4.1. Kiến trúc và Tham số chính xác

| Cấu hình | $L$ | $d$ | $h$ ($d_k$) | $d_{ff}$ | $V$ | $S$ | Emb Params | Non-Emb Params | **Exact Total (Tied)** | Untied Params | FP32 / FP16 Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1M (Debug/Unit)** | 3 | 128 | 4 (32) | 320 | 4,096 | 256 | 524,288 | 566,144 | **1,090,432** (1.09M) | 1,614,720 | 4.16 / 2.08 MiB |
| **10M (Micro Val)** | 8 | 256 | 4 (64) | 704 | 16,384 | 512 | 4,194,304 | 6,426,880 | **10,621,184** (10.62M) | 14,815,488 | 40.52 / 20.26 MiB |
| **50M (Starter ⭐)** | 12 | 512 | 8 (64) | 1,536 | 16,384 | 512 | 8,388,608 | 40,907,264 | **49,295,872** (49.30M) | 57,684,480 | 188.05 / 94.02 MiB |
| **100M (Base Scale)** | 12 | 768 | 12 (64) | 2,048 | 16,384 | 1,024 | 12,582,912 | 84,953,856 | **97,536,768** (97.54M) | 110,119,680 | 372.07 / 186.04 MiB |
| **350M (Medium)** | 24 | 1,024 | 16 (64) | 2,816 | 32,768 | 1,024 | 33,554,432 | 308,331,520 | **341,885,952** (341.89M) | 375,440,384 | 1,304.19 / 652.10 MiB |

*Kiểm tra nhanh cấu trúc mỗi block (`10M` -> `50M`):*
- `10M`: $\text{Attn/L} = 4 \times 256^2 = 262{,}144$; $\text{FFN/L} = 3 \times 256 \times 704 = 540{,}672$; $\text{Norm/L} = 512 \Rightarrow 803{,}328/\text{layer}$.
- `50M`: $\text{Attn/L} = 4 \times 512^2 = 1{,}048{,}576$; $\text{FFN/L} = 3 \times 512 \times 1{,}536 = 2{,}359{,}296$; $\text{Norm/L} = 1{,}024 \Rightarrow 3{,}408{,}896/\text{layer}$.

### 4.2. Bộ nhớ (VRAM / RAM), Batching & Thời gian Training ước tính

| Cấu hình | Micro $B \times \text{GA}$ | Eff. Batch (Tokens/step) | Tokens ($20N$) & Steps | VRAM FP32 *(Static+Act+Ovh)* | VRAM AMP *(Static+Act+Ovh)* | Host RAM Min (Đề xuất) | FLOPs/tok & Total FLOPs | **T4 FP32** *(Thực tế)* | **T4 FP16** *(Nếu có Scaler)* | **RTX 3090** *(BF16)* | **L4** *(BF16)* | **RTX 4090** *(BF16)* | **A100** *(BF16)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1M** | 32 × 2 | 64 seqs (`16,384`) | `21.81M` (`1,332` steps) | **1.86 GiB** *(0.02+0.65+1.20)* | **1.67 GiB** *(0.02+0.45+1.20)* | 3 GB (16 GB) | `7.72e6` / `1.68e14` | **~0.08–0.15h** *(launch-bound)* | < 0.05h | < 0.02h | < 0.02h | < 0.02h | < 0.01h |
| **10M** | 16 × 4 | 64 seqs (`32,768`) | `212.42M` (`6,483` steps) | **4.55 GiB** *(0.16+3.19+1.20)* | **3.47 GiB** *(0.18+2.09+1.20)* | 3 GB (16 GB) | `7.63e7` / `1.62e16` | **~2.2–3.7h** *(MFU 15–25%)* | ~0.46–0.70h | ~0.21h | ~0.12h | ~0.10–0.15h | ~0.04h |
| **50M ⭐** | 8 × 16 | 128 seqs (`65,536`) | `985.92M` (`15,044` steps) | **5.81 GiB** *(0.73+3.88+1.20)* | **4.21 GiB** *(0.83+2.19+1.20)* | 4 GB (16 GB) | `3.34e8` / `3.29e17` | **~32.2–37.6h** *(MFU 30–35%)* | ~7.03h | ~4.29h | ~2.52h | **~1.85–2.2h** | ~0.84h |
| **100M** | 4 × 32 | 128 seqs (`131,072`) | `1,950.74M` (`14,883` steps) | **10.28 GiB** *(1.45+7.63+1.20)* | **6.90 GiB** *(1.64+4.06+1.20)* | 6 GB (16 GB) | `6.99e8` / `1.36e18` | ~133.5h *(quá chậm)* | ~29.1h | ~17.8h | ~10.4h | **~7.65h** | ~3.47h |
| **350M** | 1 × 128 | 128 seqs (`131,072`) | `6,837.72M` (`52,168` steps) | **11.33 GiB** *(5.09+5.03+1.20)* | **9.57 GiB** *(5.73+2.64+1.20)* | 13 GB (26 GB) | `2.35e9` / `1.61e19` | ~1,577h *(bất khả thi)* | ~344h *(bất khả thi)* | ~210h | ~123h | ~90.3h | ~40.9h |

*(Lưu ý VRAM tại `350M`: phải giảm `micro_batch = 1` và `GA = 128`; nếu đặt `micro_batch = 2` ở FP32, VRAM vọt lên `15.27+ GiB` và dễ OOM trên T4 16 GiB khi không có Activation Checkpointing).*

---

## 5. Đề xuất Cấu hình Khởi đầu & Khả năng Mở rộng Không Đổi Code

### 5.1. Đề xuất cho ngân sách Cloud hạn chế: Lộ trình `10M` $\rightarrow$ `50M`
1. **Chạy kiểm chứng trên `10M` (`10.62M` params) đầu tiên:** Chỉ tốn **~2.2–3.7 giờ** trên 1× Kaggle T4 miễn phí (**\$0**). Đủ lớn để thấy rõ mô hình học chính tả tiếng Việt, dấu câu và cấu trúc câu đơn, nhưng đủ rẻ để bạn sửa lỗi pipeline hoặc thử nghiệm siêu tham số trong 1 buổi tối.
2. **Chạy Flagship Starter trên `50M` (`49.30M` params, ~1B tokens):** Vừa khít **5.81 GiB VRAM** ở FP32 (còn dư >10 GiB trên T4 nên có thể tăng `micro_batch` lên `12` để đạt `7.75 GiB` VRAM nếu muốn tăng hiệu suất). Có thể hoàn thành bằng **0 USD trong ~1.5 tuần quota Kaggle Free** (3–4 phiên × 10.5 giờ với checkpoint resume), hoặc thuê **RTX 4090 ~2.2 giờ với chi phí ~\$1.50 USD**.
3. **Dùng chung Tokenizer `V = 16,384` cho `10M`, `50M`, `100M`:** Đây là quyết định Ponytail rất lợi hại: toàn bộ file binary `.bin` đã tokenize cho `10M` được **tái sử dụng 100%** cho `50M` và `100M`, và cho phép so sánh trực tiếp `Validation Loss` / `Perplexity` trên cùng hệ quy chiếu.

### 5.2. Mở rộng quy mô không cần viết lại Kiến trúc
Trong mã nguồn Rust tương lai (`src/config.rs` & `src/model.rs`), toàn bộ model được khởi tạo từ `ModelConfig`:
- Số tầng `L` là một `Vec<TransformerBlock>` duyệt tuần tự bằng vòng lặp `for block in &self.blocks`.
- Bảng RoPE được tính động theo `(max_seq_len, d_model / n_heads, rope_theta)`.
- Causal Mask được cắt lát (slice) động theo độ dài chuỗi thực tế `[0..seq_len, 0..seq_len]`.

Do đó, chuyển từ `1M` $\rightarrow$ `10M` $\rightarrow$ `50M` $\rightarrow$ `100M` $\rightarrow$ `350M` chỉ là thay đổi file `--config configs/50m_starter.toml`, không sửa bất kỳ dòng code Rust nào trong kiến trúc Transformer.
