# Tạ Công Bình (2A202603628) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & dữ liệu:** Phát hiện đồ bảo hộ lao động (object detection) bằng `yolo26n.pt` trên bộ **`construction-ppe`** (nguồn Ultralytics, giấy phép **CC BY 4.0**, 1.000 ảnh công trường, **12 lớp** gồm người, xe nâng và các lớp đồ bảo hộ có/không có như `Person`, `helmet`/`no_helmet`, `vest`/`no_vest`, `gloves`/`no_gloves`, `boots`/`no_boots`, `goggles`/`no_goggle`, `forklift`).
- **Chia tập không rò rỉ:** Tập dữ liệu được `tools/prepare_data.py` chia thành **600 ảnh train / 200 ảnh val / 200 ảnh test** và dùng chung một `data_sha256` (`1b4a8224...`) cũng như `data_splits_sha256` cho mọi thí nghiệm để không có rò rỉ giữa train, val và test.
- **Metric & người dùng:** Metric chính là **`mAP50-95`** (đo chất lượng định vị và phân loại tổng thể), metric phụ là **`recall`** (kèm `mAP50` và `precision`). Người dùng là kỹ sư/hệ thống giám sát an toàn công trường; **lỗi bỏ sót (FN) đắt hơn báo nhầm (FP)** vì bỏ sót công nhân không đội mũ, không mang áo phản quang hay giày bảo hộ dẫn trực tiếp tới rủi ro tai nạn lao động, trong khi báo nhầm chỉ tốn thêm công kiểm tra lại ảnh.

## 2. Baseline

- **Cấu hình (`base_s0`):** `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0`, `optimizer=AdamW`, `lr0=0.002` với lịch **linear** mặc định. Theo log `results.csv`, **LR thật sự (`lr/pg0`)** đạt đỉnh **`0.001852`** ở epoch 3 (do linear decay bắt đầu ngay trong warmup) rồi giảm tuyến tính về **`0.000086`** ở epoch 30.
- **Thiết bị & chi phí:** GPU Colab **Tesla T4** (`Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`), mất **`7.72 phút`**.
- **Số đo trên `val` (`base_s0`):** `mAP50-95 = 0.5167`, `mAP50 = 0.7395`, `precision = 0.8540`, `recall = 0.6765` (12/12 lớp).
- **Lệnh chạy lại:**

```bash
python tools/prepare_data.py --source construction-ppe --name construction-ppe
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
```

## 3. Chẩn đoán

![](runs/base_s0/n20_curves.png)

- **Đọc đường cong (`base_s0`):** `train/box_loss` giảm đều từ `1.702` xuống `1.169`, và `val/box_loss` giảm từ `1.847` xuống `1.107` cho tới tận epoch 30 — **chưa có dấu hiệu overfit** (`val/box_loss` không bật tăng). Tuy nhiên, đường `lr/pg0` giảm tuyến tính rất sớm ngay sau epoch 3 (`0.001852 → 0.000086`), khiến `val mAP50-95` tăng chậm dần ở giai đoạn cuối (hội tụ chưa tối ưu dưới lịch LR linear).

| Mẫu dự đoán sai trên val (batch 0) | Mẫu dự đoán sai trên val (batch 1) |
|---|---|
| ![](figures/val_batch0_pred.jpg) | ![](figures/val_batch1_pred.jpg) |

- **Phân tích ảnh lỗi trên `val` (`runs/_val/base_s0_val/`):**
  1. Các vật thể nhỏ hoặc cận mặt như `goggles`/`no_goggle`, `gloves`/`no_gloves`, `boots` có confidence thấp (`0.3–0.5`) hoặc bị chồng/nhầm giữa cặp nhãn có và không có phụ kiện (`val_batch0_pred.jpg`).
  2. Ảnh góc rộng từ trên cao hoặc khu vực nhà kho/buổi tối thiếu sáng (`val_batch1_pred.jpg`) làm `Person`, `helmet`, `boots`, `vest` rất nhỏ, tụt confidence xuống `0.3–0.4` và dễ bỏ sót.
  3. Một số đối tượng sát mép ảnh hoặc bị che khuất (`Person`, `forklift`) bị bắt thiếu khung hoặc tự tin thấp.
- **Ba giả thuyết kiểm được:**
  - **H1 (`wsd`):** Thay lịch linear bằng **WSD** (`--schedule wsd --decay 0.2`) giữ `lr/pg0` ở `0.002` lâu hơn rồi mới giảm trong 20% epoch cuối giúp mô hình tối ưu sâu hơn trước khi hội tụ.
  - **H2 (`hsv`):** Tăng biến thiên độ sáng (`hsv_v=0.6`) giúp mô hình bền hơn trước ảnh công trường thiếu sáng/ngược sáng như ở batch 1.
  - **H3 (`lpft`):** Đóng băng 10 lớp backbone trong 10 epoch đầu rồi mở fine-tune (`--lpft 10 --freeze-layers 10`) giúp tránh phá hỏng đặc trưng pretrained trên tập train nhỏ 600 ảnh.

## 4. Thí nghiệm

| Run | Thay đổi so với baseline | Giả thuyết kiểm | `val mAP50-95` | `val Recall` | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (linear, `AdamW`, `lr0=0.002`, `seed=0`) | — | 0.5167 | 0.6765 | 7.72 | Baseline chuẩn; LR thật đạt đỉnh 0.001852 ở ep 3 rồi giảm tuyến tính |
| `wsd_s0` | `--schedule wsd --decay 0.2` (`seed=0`) | H1 | **0.5200** | **0.6798** | 7.59 | Cải thiện cả `mAP50-95` (+0.0033) và `recall` (+0.0034); LR thật giữ 0.002 tới pha decay |
| `hsv_s0` | `hsv_v=0.6` (`seed=0`) | H2 | 0.5128 | 0.6686 | 7.88 | **Giảm nhẹ** (-0.0039); biến thiên sáng quá mạnh làm nhiễu đặc trưng màu áo/mũ bảo hộ |
| `lpft_s0` | `--lpft 10 --freeze-layers 10` (`seed=0`) | H3 | 0.4882 | 0.6212 | 7.73 | **Thất bại rõ** (-0.0285); stage 2 chỉ có 20 epoch với LR giảm 10x (0.0002 → 0.000012) nên chưa hội tụ |
| `base_s1` | Baseline (`seed=1`) | — | 0.5146 | 0.6746 | 7.90 | Seed ghép cặp 1 cho baseline |
| `wsd_s1` | `--schedule wsd --decay 0.2` (`seed=1`) | H1 | **0.5176** | **0.6871** | 7.83 | Tiếp tục thắng `base_s1` (+0.0030 `mAP50-95`, +0.0126 `recall`) |
| `base_s2` | Baseline (`seed=2`) | — | 0.5160 | 0.6636 | 7.69 | Seed ghép cặp 2 cho baseline |
| `wsd_s2` | `--schedule wsd --decay 0.2` (`seed=2`) | H1 | **0.5164** | **0.6794** | 7.76 | Thắng nhẹ `base_s2` (+0.0004 `mAP50-95`), tăng mạnh `recall` (+0.0158) |

![](runs/val_bars.png)

## 5. So sánh công bằng

```text
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5167  B 0.5200  B-A +0.0033
  seed 1:  A 0.5146  B 0.5176  B-A +0.0030
  seed 2:  A 0.5160  B 0.5164  B-A +0.0004
mean B-A +0.0022   [min, max] of 3 paired differences [+0.0004, +0.0033] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6765  B 0.6798  B-A +0.0034
  seed 1:  A 0.6746  B 0.6871  B-A +0.0126
  seed 2:  A 0.6636  B 0.6794  B-A +0.0158
mean B-A +0.0106   [min, max] of 3 paired differences [+0.0034, +0.0158] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

Baseline: base
Cấu hình chốt: wsd

- **Diễn giải:** Trên 3 cặp seed `[0, 1, 2]`, `wsd` vượt `base` ở cả 3/3 seed về **`mAP50-95`** (trung bình `+0.0022`, khoảng `[+0.0004, +0.0033]`, không cắt 0) lẫn **`recall`** (trung bình `+0.0106`, khoảng `[+0.0034, +0.0158]`, không cắt 0 — không bị đánh đổi precision/recall). Tuy nhiên với `n = 3` cặp (`p_signflip = 0.250`, chưa đủ 5 cặp để ước tính CI bootstrap), kết quả chỉ cho thấy xu hướng cải thiện nhất quán chứ chưa đủ bằng chứng thống kê mạnh.

## 6. Ngưỡng

![](runs/wsd_s0/threshold.png)

- **Chọn ngưỡng trên `val` (`wsd_s0`, quy tắc `F1`):** `tools/calibrate.py` chọn **`conf = 0.4104`**, cho `precision = 0.8955` và `recall = 0.6672` (so với mặc định `0.2503` cho `precision = 0.7904`, `recall = 0.7095`).
- **Liên hệ người dùng ở Mục 1:** Ngưỡng `0.4104` được khóa để đánh giá test nhằm cân bằng P/R theo F1 và giảm cảnh báo giả (`P` tăng từ `0.7904 → 0.8955`). Tuy nhiên khi vận hành thực tế tại công trường nơi lỗi bỏ sót đắt hơn báo nhầm, người dùng nên hạ ngưỡng xuống khoảng `0.25` (hoặc calibrate theo `--rule recall --target 0.70`) để giữ `recall >= 0.70` dù phải chấp nhận kiểm tra thêm một số cảnh báo giả.

## 7. Test (một lần)

- **Số lượt đo test:** **`1 lần`** (theo `runs/TEST_LOG.txt`: `2026-12-04 05:46:37	wsd_s0	threshold=0.4104`).
- **Kết quả trên tập `test` (`wsd_s0` tại `threshold = 0.4104`):** `mAP50-95 = 0.5247`, `mAP50 = 0.7373`, `precision = 0.8622`, `recall = 0.6735` (12/12 lớp).
- **So sánh test với val:** So với trên `val` (`mAP50-95 = 0.5200`, `mAP50 = 0.7418`, `precision = 0.8647`, `recall = 0.6798`), kết quả trên `test` rất sát và ổn định (`+0.0047` ở `mAP50-95`, `-0.0063` ở `recall`), cho thấy mô hình không bị overfit tập `val`.

## 8. Hạn chế và bước tiếp

- **Hạn chế:** (1) Số cặp seed còn ít (`3` cặp, chưa đủ ≥ 5 cặp để tính CI bootstrap); (2) tập `val` và `test` mỗi tập chỉ có 200 ảnh nên dao động theo mẫu còn đáng kể; (3) mới chạy 30 epoch (đường `val/box_loss` vẫn đang giảm), chỉ dùng model nano (`yolo26n.pt`) ở `imgsz=640` và một nguồn dữ liệu `construction-ppe`.
- **Bước tiếp nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:** Ưu tiên bổ sung **500 ảnh công trường có nhãn tập trung vào góc xa/trên cao, ánh sáng yếu và các phụ kiện nhỏ** (`goggles`, `gloves`, `boots`), sau đó thử nâng `imgsz=800` hoặc `yolo26s.pt` với lịch `wsd` chạy `epochs=60` và lặp lại trên **≥ 5 seed ghép cặp** để kiểm chứng bằng khoảng tin cậy bootstrap.

## 9. Cách chạy lại

- **Môi trường đã chạy:** Colab **Tesla T4**, `Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`, notebook [`notebooks/n20_colab.ipynb`](notebooks/n20_colab.ipynb).
- **Chuỗi lệnh tái lập đầy đủ từ repo sạch:**

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe --name construction-ppe

# Baseline (3 seeds) & các kỹ thuật (seed 0..2)
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
python tools/plots.py runs/base_s0

python tools/train.py --name wsd_s0 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --reuse
python tools/train.py --name hsv_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --reuse
python tools/train.py --name lpft_s0 --reuse --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml --reuse

for s in 1 2; do
  python tools/train.py --name base_s${s} --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=${s}
  python tools/evaluate.py runs/base_s${s} --data data/construction-ppe/data.yaml --reuse
  python tools/train.py --name wsd_s${s} --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=${s}
  python tools/evaluate.py runs/wsd_s${s} --data data/construction-ppe/data.yaml --reuse
done

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/wsd_s0 runs/wsd_s1 runs/wsd_s2 --bars --out runs/val_bars.png
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse
python verify.py
```
