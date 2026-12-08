# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: vũ văn hảo 2A202603419 · Máy: Intel Core i7-13700H, RAM 32 GB, GPU tích hợp Intel Iris Xe (không có GPU rời), Windows 11 · Engine + phiên bản: llama.cpp b13070 (commit b40e0def7), bản win-vulkan-x64
Model: Qwen3-0.6B (nhỏ hơn model của đề, xem Giới hạn) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b13070, Vulkan) với **Qwen3-0.6B-Q8_0**, `-np 4`, đặt khối system + tool cố định ở đầu prompt, giờ và câu hỏi ở cuối. Dưới SLO, knee của `-np 4` là **1.36** req/s (`-np 1` và `-np 2`: 0.453), goodput tại đó 1,20 req/s, ITL p50 55 ms. Q8_0 qua gate; Q4_K_M decode nhanh hơn 48 % nhưng **trượt** gate nên không dùng.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1.36 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16).

| Config | layers × kv_heads × head_dim | bytes/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|
| Qwen3-0.6B, 1.7B | 28 × 8 × 128 | 114.688 | 448 |
| Qwen3-4B, 8B | 36 × 8 × 128 | 147.456 | 576 |
| Qwen3-14B | 40 × 8 × 128 | 163.840 | 640 |

Đối chiếu với llama-server (`-v`, Qwen3-0.6B-Q4_K_M, `-c 4096`): f16 tính 448,00 / server 448,00 MiB; KV q8_0 238,00 / 238,00; KV q4_0 126,00 / 126,00. Lệch 0 %: Qwen3 là attention GQA chuẩn nên công thức áp dụng nguyên.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 16:57 08/12/2026, trước khi đo, sau khi đã đọc README và báo cáo mẫu của GV):** A nhanh hơn B ít nhất 10 lần vì A lấy lại được gần cả ~3.000 token từ cache còn B gần như không; `--cache-reuse 256` không cứu được B.

Đo 20 lượt mỗi biến thể, `-np 1`, Qwen3-0.6B-Q4_K_M:

| Biến thể | TTFT trung vị | prompt_n (phải tính) | cache_n (lấy từ cache) |
|---|---|---|---|
| A · reuse 0 | **175** ms | 42 | 2990 |
| B · reuse 0 | 4143 ms | 3018 | 14 |
| B · reuse 256 | 4316 ms | 3018 | 14 |

Kết quả khớp dự đoán: B chậm hơn A khoảng 24 lần, và `--cache-reuse 256` không cứu được. Giờ nằm ở đầu nên token đổi ngay từ đầu prompt, mọi thứ phía sau phải tính lại (cache_n chỉ còn 14). README giải thích: vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt.

Thí nghiệm tuỳ chọn `--trim-demo` (bỏ hẳn một đoạn ghi chú ở đầu): reuse 0 cho TTFT 4152 ms (prompt_n 3000), reuse 256 cho 145 ms (cache_n 3002). Đây là trường hợp `--cache-reuse` có tác dụng.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc 16:57, đo lúc 17:06): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với BF16. Lý do: trợ lý tra đơn và gọi tool, sai một token có thể sai mã đơn hoặc sai tool.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 81.9 ± 0.5 | 1585 ± 8 | 0.0583 | 85.3 | 16 | **trượt** (cửa 1 và 3) |
| Qwen3-0.6B-Q8_0 | 0.60 | 55.4 ± 0.2 | 861 ± 8 | 0.0015 | 97.5 | 22 | qua |
| Qwen3-0.6B-BF16 | 1.12 | 37.7 ± 3.3 | 816 ± 64 | 0.0000 | 100.0 | 21 | qua |

llama-bench lặp 5 lần; KLD đo 8 chunk × 512 token so với base logits BF16.

Quant tăng tốc decode (37,7 → 55,4 → 81,9 t/s). Với prefill, Q8_0 gần như bằng BF16 (861 so với 816 t/s, trong mức nhiễu), **nhưng Q4_K_M nhanh gần gấp đôi (1585 t/s)**. Điểm này trái với nhận định "quant không tăng tốc prefill" của đề; chúng tôi chưa xác định nguyên nhân (có thể do iGPU dùng chung RAM nên bị giới hạn băng thông bộ nhớ). Q8_0 hơn BF16 một câu: 30 câu không đủ phân biệt chênh ±1.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Dự đoán (ghi lúc 16:57 08/12/2026, trước khi đo):** trên iGPU Iris Xe dùng chung RAM, `-np 1` hoặc `-np 2` cho knee cao nhất; `-np 4` chỉ làm ITL tăng.

Open-loop Poisson, Qwen3-0.6B-Q8_0, 20 request mỗi mức, 32 token đầu ra, prefix chung đã warm-up ở mọi slot, `-c = 4096 × -np`.

| rate (req/s) | p95 TTFT np1 | p95 TTFT np2 | p95 TTFT np4 |
|---|---|---|---|
| 0.453 | 1,70 s | 1,25 s | 0,44 s |
| 0.680 | 2,04 s | 2,02 s | 1,63 s |
| 0.906 | 2,77 s | 1,82 s | 0,60 s |
| 1.133 | 4,70 s | 2,41 s | 0,88 s |
| 1.360 | 7,23 s* | 2,25 s | 0,74 s |
| 1.813 | – | 5,23 s* | 3,48 s |
| 2.266 | – | – | 3,81 s* |
| 2.719 | – | – | 3,95 s* |
| **knee** | **0.453** | **0.453** | **1.36** |
| goodput cao nhất (req/s) | 0,59 | 0,91 | 1,20 |
| ITL p50 (ms) | 25–28 | 33–42 | 34–71 |

\* hàng chờ đang dài ra. – không đo (script dừng khi đã vỡ SLO xa).

Knee là rate cao nhất còn đạt SLO, quét từ thấp lên và dừng ở lần trượt đầu tiên. Vì vậy knee của `-np 2` chỉ là 0.453: mức 0.680 cho p95 2,02 s, vượt SLO 0,02 s, dù mức 0.906 lại đạt (1,82 s). Chênh nhỏ này nằm trong nhiễu của 20 request, nên knee thật của `-np 2` có thể gần 0,9.

**Dự đoán sai:** `-np 4` không chỉ làm ITL tăng mà còn cho p95 TTFT thấp nhất và goodput cao nhất. Giá phải trả là ITL p50 tăng từ khoảng 25 ms (`-np 1`) lên 55 ms tại knee, vẫn dưới SLO 100 ms; KV cache cấp phát cũng tăng theo `-c` (16.384 token × 114.688 B = 1.792 MiB).

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-0.6B thay vì 8B, nên số tuyệt đối (TTFT, t/s, knee) và thứ tự các `-np` không suy ra được cho 8B. Điểm tiếng Việt thấp ngay cả ở BF16 (21/30): "qua gate" chỉ nghĩa là không tệ hơn BF16, chưa đủ để đưa vào vận hành.
- **Chưa đo `-np 8`:** `-np 4` là mức tốt nhất trong ba mức đã đo, chưa chắc là điểm tối ưu.
- **Mỗi mức tải chỉ chạy một lần, 20 request:** p95 là giá trị thứ 19, đường cong răng cưa (ví dụ `-np 4`: 1,63 s ở 0.680 nhưng 0,60 s ở 0.906).
- **Máy không được cô lập:** IDE và các tiến trình khác vẫn chạy trong lúc đo; không kiểm soát nhiệt độ hay chế độ nguồn. iGPU dùng chung RAM với CPU.
- **Thứ tự prompt đo trên Q4_K_M** (bản trượt gate), không phải Q8_0: hiệu ứng cache giữ nguyên nhưng TTFT tuyệt đối sẽ khác.
- **Gate hẹp:** KLD chỉ 8 chunk × 512 token văn bản LogiX tự sinh; 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn; chưa đo cửa 2 (context dài).
- **Sửa starter:** `servekit/server.py` được sửa để tắt llama-server được trên Windows (SIGTERM thay SIGINT); không ảnh hưởng phép đo.
