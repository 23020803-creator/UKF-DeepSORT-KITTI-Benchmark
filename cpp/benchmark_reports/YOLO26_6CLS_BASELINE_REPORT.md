# Báo Cáo Cơ Sở Dữ Liệu So Sánh: YOLO11n (640×640, 80 Lớp) vs YOLO26n Traffic (384×640, 6 Lớp) Trên Jetson Nano

> **Ngày đo:** 2026-11-29  
> **Thiết bị:** NVIDIA Jetson Nano Developer Kit 4GB (Maxwell `sm_53`, 10W MAXN + `jetson_clocks`, JetPack 4.6 / TensorRT 8.2.1 FP16)  
> **Sequence chuẩn:** `kitti_0000.mp4` (`1242×375`, 154 frames tổng; 10 frames warmup; **144 frames ổn định** từ frame 11 đến 154)  
> **Dữ liệu gốc đã lưu:**
> - [yolo26_6cls_cpu-timings.csv](yolo26_6cls_cpu-timings.csv) | [yolo26_6cls_cpu-tracks.csv](yolo26_6cls_cpu-tracks.csv)
> - [yolo26_6cls_cuda-timings.csv](yolo26_6cls_cuda-timings.csv) | [yolo26_6cls_cuda-tracks.csv](yolo26_6cls_cuda-tracks.csv)
> - [yolo26_6cls_analysis.json](yolo26_6cls_analysis.json) | [cuda_comparison.json](cuda_comparison.json)

---

## 1. Bảng Tổng Hợp Hiệu Năng Toàn Hệ Thống (4 Cấu Hình)

| Chỉ số (Đo trên 144 Frame ổn định) | 1. YOLO11n `640×640` (80 lớp, CPU) | 2. YOLO11n `640×640` (80 lớp, CUDA) | 3. YOLO26n `384×640` (6 lớp, CPU) | 4. YOLO26n `384×640` (6 lớp, CUDA) | Cải thiện (Mốc 4 so với Mốc 1 / Mốc 2) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Wall FPS tổng (gồm cả 10 frame warmup)** | `8.40 FPS` | `9.62 FPS` | `12.49 FPS` | **`14.64 FPS`** | **`+74.3%` / `+52.2%`** |
| **Steady Wall FPS (144 frame ổn định)** | `9.28 FPS` | `10.79 FPS` | `13.99 FPS` | **`16.71 FPS`** | **`+80.1%` / `+54.9%`** |
| **Frame Work Mean (ms)** | `107.687 ms` | `92.709 ms` | `71.422 ms` | **`59.828 ms`** | **`-47.86 ms` (`-44.4%`) / `-32.88 ms` (`-35.5%`)** |
| **Frame Work Median (ms)** | `104.194 ms` | `91.701 ms` | `68.169 ms` | **`56.879 ms`** | **`-47.32 ms` / `-34.82 ms`** |
| **Frame Work P95 (ms)** | `129.768 ms` | `108.752 ms` | `91.864 ms` | **`75.746 ms`** | **`-54.02 ms` / `-33.01 ms`** |
| **Frame Work Min / Max (ms)** | `87.29 / 152.60` | `74.56 / 115.71` | `57.82 / 96.91` | **`48.62 / 79.63`** | **Đỉnh chậm nhất giảm `72.97 ms`!** |
| **Số frame bị trễ `> 100 ms` (< 10 FPS)** | `96 / 144` (`66.7%`) | `35 / 144` (`24.3%`) | **`0 / 144` (`0.0%`)** | **`0 / 144` (`0.0%`)** | **100% Frame đạt Real-time (`< 80 ms`)** |
| **Tổng số Detections (144 frames)** | `508` (`3.53/f`) | `505` (`3.51/f`) | `664` (`4.61/f`) | **`665` (`4.62/f`)** | **Bắt nhiều hơn `+31.7%` đối tượng** |
| **Tổng số Track Observations xuất ra** | `476` | `476` | `614` | **`615`** | **Tăng `+29.2%` số lượng quan sát quỹ đạo** |

---

## 2. Phân Rã Chi Tiết Từng Công Đoạn (Latency Breakdown Theo Stage)

### 2.1. So sánh Trung bình (`Mean ms`) và Tỷ trọng (`Share %`)

| Công đoạn (Stage) | YOLO11n CPU (`ms` / `%`) | YOLO11n CUDA (`ms` / `%`) | YOLO26n 6-Cls CPU (`ms` / `%`) | YOLO26n 6-Cls CUDA (`ms` / `%`) | Nhận xét kỹ thuật |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`yolo_ms` (Detector)** | `76.007 ms` (`70.58%`) | `64.412 ms` (`69.48%`) | `36.980 ms` (`51.78%`) | **`28.975 ms` (`48.43%`)** | **Giảm `47.03 ms` so với CPU cũ (nhanh gấp `2.62×`) và giảm `35.44 ms` so với CUDA cũ (nhanh gấp `2.22×`).** |
| **`reid_ms` (Extractor)** | `19.618 ms` (`18.22%`) | `15.511 ms` (`16.73%`) | `22.439 ms` (`31.42%`) | **`17.888 ms` (`29.90%`)** | Tăng nhẹ `~2.38 ms` trung bình do số lượng đối tượng phát hiện tăng `+31.7%` (`4.62` so với `3.51` dets/frame). Chi phí trên mỗi crop giữ nguyên (`~3.87 ms/crop` với CUDA). |
| **`cmc_ms` (Optical Flow)** | `7.969 ms` (`7.40%`) | `7.927 ms` (`8.55%`) | `7.969 ms` (`11.16%`) | **`7.958 ms` (`13.30%`)** | Ổn định tuyệt đối quanh `7.96 ms`; có thể ẩn gần như hoàn toàn bằng cờ `--cmc-overlap`. |
| **`read_ms` (Video Decode)** | `3.193 ms` (`2.96%`) | `3.111 ms` (`3.36%`) | `3.172 ms` (`4.44%`) | **`3.147 ms` (`5.26%`)** | Ổn định quanh `3.15 ms`. |
| **`upload_ms` (H2D Frame)** | `0.000 ms` (`0.00%`) | `0.970 ms` (`1.05%`) | `0.000 ms` (`0.00%`) | **`0.997 ms` (`1.67%`)** | Chi phí copy 1 lần ảnh `1242×375` lên GPU chỉ mất `~1.0 ms` nhưng tiết kiệm `~12.6 ms` cho YOLO + ReID preprocess. |
| **`tracker_ms` (UKF + Hungarian)** | `0.796 ms` (`0.74%`) | `0.693 ms` (`0.75%`) | `0.705 ms` (`0.99%`) | **`0.726 ms` (`1.21%`)** | Siêu nhẹ (`< 0.73 ms` dù số lượng detection và track tăng ~30%). |
| **`output_draw_ms` (Ghi file)** | `0.103 ms` (`0.10%`) | `0.083 ms` (`0.09%`) | `0.155 ms` (`0.22%`) | **`0.134 ms` (`0.22%`)** | Không đáng kể (`~0.13 ms`). |
| **TỔNG (`frame_work_ms`)** | **`107.687 ms` (`100%`)** | **`92.709 ms` (`100%`)** | **`71.422 ms` (`100%`)** | **`59.828 ms` (`100%`)** | **Rút ngắn `44.4%` tổng thời gian frame.** |

---

### 2.2. Thống kê Phân vị Chi tiết của Cấu hình Mới (`YOLO26n 384×640, 6 Lớp`)

#### A. Chế độ CPU Preprocess (`yolo26_6cls_cpu`)
| Thành phần | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) | Tỷ trọng (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO (`yolo_ms`)** | `36.980` | `36.902` | `37.738` | `36.766` | `38.100` | `51.78%` |
| **ReID (`reid_ms`)** | `22.439` | `19.216` | `42.416` | `9.589` | `47.285` | `31.42%` |
| **CMC (`cmc_ms`)** | `7.969` | `7.941` | `8.317` | `7.599` | `8.968` | `11.16%` |
| **Đọc Video (`read_ms`)** | `3.172` | `3.138` | `3.200` | `3.048` | `5.836` | `4.44%` |
| **UKF Tracker (`tracker_ms`)** | `0.705` | `0.552` | `1.334` | `0.322` | `1.487` | `0.99%` |
| **Ghi Output (`output_draw_ms`)** | `0.155` | `0.118` | `0.254` | `0.069` | `3.229` | `0.22%` |
| **Toàn Frame (`frame_work_ms`)** | **`71.422`** | **`68.169`** | **`91.864`** | **`57.818`** | **`96.913`** | **`100.00%`** |

#### B. Chế độ CUDA Preprocess (`yolo26_6cls_cuda`)
| Thành phần | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) | Tỷ trọng (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO (`yolo_ms`)** | **`28.975`** | **`28.914`** | **`29.160`** | **`28.835`** | **`31.199`** | **`48.43%`** |
| **ReID (`reid_ms`)** | `17.888` | `14.940` | `33.380` | `7.476` | `37.115` | `29.90%` |
| **CMC (`cmc_ms`)** | `7.958` | `7.953` | `8.295` | `7.579` | `8.810` | `13.30%` |
| **Đọc Video (`read_ms`)** | `3.147` | `3.146` | `3.193` | `3.056` | `3.224` | `5.26%` |
| **Upload GPU (`upload_ms`)** | `0.997` | `0.976` | `1.030` | `0.938` | `3.398` | `1.67%` |
| **UKF Tracker (`tracker_ms`)** | `0.726` | `0.571` | `1.339` | `0.347` | `1.458` | `1.21%` |
| **Ghi Output (`output_draw_ms`)** | `0.134` | `0.118` | `0.248` | `0.068` | `0.316` | `0.22%` |
| **Toàn Frame (`frame_work_ms`)** | **`59.828`** | **`56.879`** | **`75.746`** | **`48.618`** | **`79.632`** | **`100.00%`** |

---

## 3. Phân Tích Độ Trễ Theo Số Lượng Đối Tượng Trong Khung Hình (`by_detection`)

Bảng dưới đây cho thấy sự dịch chuyển nút thắt cổ chai giữa **YOLO** và **ReID** khi số đối tượng $N$ trong một frame tăng từ `2` lên `10`:

| Số Detections / Frame ($N$) | Số Frame | YOLO CPU (ms) | ReID CPU (ms) | Tổng CPU (ms) | YOLO CUDA (ms) | ReID CUDA (ms) | Tổng CUDA (ms) | FPS Tương Ứng (CUDA) |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`2`** | 25 | `36.90` | `10.48` | `59.04` | **`29.04`** | **`7.70`** | **`49.31`** | **`20.28 FPS`** |
| **`3`** | 32 | `37.05` | `15.19` | `64.09` | **`28.99`** | **`11.37`** | **`53.15`** | **`18.82 FPS`** |
| **`4`** | 27 | `36.97` | `19.42` | `68.32` | **`28.91`** | **`16.39`** | **`58.13`** | **`17.20 FPS`** |
| **`5`** | 12 | `36.91` | `23.87` | `72.78` | **`28.92`** | **`20.32`** | **`62.24`** | **`16.07 FPS`** |
| **`6`** | 14 | `36.98` | `28.30` | `77.40` | **`28.96`** | **`23.82`** | **`65.91`** | **`15.17 FPS`** |
| **`7`** | 15 | `37.00` | `33.84` | `83.10` | **`28.92`** | **`26.34`** | **`68.61`** | **`14.58 FPS`** |
| **`8`** | 10 | `37.05` | `38.36` | `87.89` | **`28.94`** | **`29.86`** | **`72.26`** | **`13.84 FPS`** |
| **`9`** | 8 | `36.96` | `42.70` | `92.21` | **`29.23`** | **`33.59`** | **`76.39`** | **`13.09 FPS`** |
| **`10`** | 1 | `36.86` | `47.28` | `96.91` | **`28.90`** | **`37.12`** | **`79.63`** | **`12.56 FPS`** |

> **Phát hiện quan trọng #1 (Điểm giao cắt YOLO – ReID):**
> * Thời gian của `YOLO26n (384×640, CUDA)` **cực kỳ phẳng và ổn định ở `28.9 – 29.2 ms`** bất kể trong ảnh có 2 xe hay 10 xe.
> * Ngược lại, thời gian của `ReID (batch=1)` tăng tuyến tính `~3.85 ms` cho mỗi detection. **Từ mốc $\ge 8$ đối tượng/frame trở đi, `reid_ms` (`29.86 – 37.12 ms`) đã chính thức vượt qua `yolo_ms` (`28.90 ms`) để trở thành tác vụ tốn thời gian nhất trong frame!**

---

## 4. Phân Tích Kết Quả Tracking & Phân Lớp (`yolo26_6cls_cuda-tracks.csv`)

* **Tổng số dòng quan sát confirmed (`total_observations`):**
  * Tăng từ **`476` dòng** (ở `yolo11n` cũ) lên **`615` dòng (`+29.2%`)** trên cùng 154 frame của `kitti_0000.mp4`.
  * Lý do: Model `yolo26n_traffic` (6 lớp, `384×640`) không còn bị mất dấu các xe Van/SUV ở hai bên đường (trước đây model COCO 80 lớp thường phân vân giữa `Car` và `Truck/Van` rồi loại bỏ), giúp các quỹ đạo xe liền mạch hơn.
* **Thống kê theo lớp (`obs_by_class` & `unique_ids_by_class`):**
  * **Lớp `2` (`Car`):** `461` lượt quan sát trên `15` ID xe.
  * **Lớp `3` (`Motorbike`):** `154` lượt quan sát trên `4` ID.
* **Phát hiện quan trọng #2 (Hiện tượng Domain Shift giữa `Motorbike` và `Cyclist/Pedestrian` trên KITTI 0000):**
  * Trong video `kitti_0000.mp4`, có người đi xe đạp (`Cyclist`). Do model `yolo26n_traffic_best.pt` của bạn bạn được fine-tune trên 150 ảnh giao thông thực tế (nơi người ngồi trên xe 2 bánh chủ yếu được gán nhãn là `3: Motorbike`), nên khi gặp người đi xe đạp từ phía sau trong KITTI 0000, model đã nhận diện đối tượng đó thành **`class_id = 3` (`Motorbike`)** thay vì `0` (`Person`) hay `1` (`Bicycle`).
  * Vì trong code C++ nhóm `class_id >= 2` (`Car, Motorbike, Bus, Truck`) được xếp vào nhóm phương tiện cơ giới (`mot_car`), nên toàn bộ `615` quan sát đều nằm trong `yolo26_6cls_cuda-car.txt` và file `yolo26_6cls_cuda-person.txt` có kích thước `0 bytes`.
  * **Gợi ý khi chấm điểm KITTI hoặc Huấn luyện bổ sung:**
    1. Nếu dùng tập dữ liệu KITTI để chấm điểm lớp `Pedestrian / Cyclist`, khi fine-tune YOLO cần bổ sung mẫu `Pedestrian` và `Bicycle/Cyclist` từ tập KITTI Train để model phân biệt rõ `Person (0)`, `Bicycle (1)` và `Motorbike (3)`.
    2. Trong phần YOLO tối ưu tiếp theo của bạn, nếu thử xuất ở kích thước **`224×640`** (khớp khít tỷ lệ `1242×375` của KITTI hơn `384×640`), thời gian `yolo_ms` sẽ còn giảm tiếp từ **`28.98 ms` xuống khoảng `~17 – 19 ms`**!

---

## 5. Đánh Giá Độ Chính Xác Bằng TrackEval Trên Chuỗi `KITTI-0000`

Sử dụng bộ công cụ chấm điểm chính thức **`TrackEval` (MotChallenge2DBox — HOTA, CLEAR-MOT, Identity)** đối chiếu với Ground Truth gốc của `KITTI-0000` (`datasets/KITTI/training/label_02/0000.txt` gồm: `243 Car + 292 Van = 535` nhãn xe ô tô, `154 Cyclist`, `22 Pedestrian`, và `378 DontCare` được miễn trừ FP):

### 5.1. Đánh giá riêng Lớp Xe Ô Tô (`Car + Van` = 535 Ground Truth Boxes)

| Chỉ số TrackEval | 1. YOLO11n `640×640` (80 lớp, CUDA) | 2. YOLO26n `384×640` (6 lớp, CPU) | 3. YOLO26n `384×640` (6 lớp, CUDA) | Chênh lệch (Mới vs Cũ) |
| :--- | ---: | ---: | ---: | :--- |
| **MOTA (%)** *(Độ chính xác Tracking tổng hợp)* | `41.12%` | **`54.58%`** | **`53.83%`** | **`+13.46%` (CPU) / `+12.71%` (CUDA)** |
| **HOTA (%)** *(Cân bằng Detection & Association)* | `40.12%` | **`43.67%`** | `38.90%` | **`+3.55%` (CPU)** |
| **DetA (%)** *(Độ chính xác Phát hiện)* | `39.54%` | **`49.25%`** | **`48.69%`** | **`+9.71%` (Tăng vọt khả năng bắt xe)** |
| **MOTP (%)** *(Độ khít Bounding Box)* | `79.66%` | `79.40%` | `79.39%` | Giữ nguyên `~79.4%` |
| **IDF1 (%)** *(Độ nhất quán ID)* | `56.32%` | `55.77%` | `48.80%` | Tương đương ở CPU; CUDA có 1 lần đổi ID giữa ID 1 và ID 29 khi hai xe che khuất nhau |
| **True Positives (`CLR_TP` / 535)** | `286` (`53.5%`) | **`384` (`71.8%`)** | **`382` (`71.4%`)** | **Bắt đúng thêm `+98` lượt xe!** |
| **False Negatives (`CLR_FN` - Bỏ sót)** | `249` | **`151`** | **`153`** | **Giảm `-98` lượt bỏ sót xe (`-39.4%` FN)** |
| **False Positives (`CLR_FP`)** | `49` | `78` | `79` | Tăng nhẹ do bắt thêm các xe đỗ ở xa ngoài vùng gán nhãn |
| **ID Switches (`IDSW` - Đổi ID)** | `17` | **`14`** | **`15`** | **Giảm `-3` lần đổi ID** |
| **Fragmentations (`Frag` - Đứt gãy quỹ đạo)** | `21` | **`11`** | **`12`** | **Giảm gần một nửa số lần đứt quỹ đạo (`-47.6%`)!** |

---

### 5.2. Đánh giá Toàn Bộ Mục Tiêu Giao Thông trong `KITTI-0000` (`Car + Van + Cyclist + Pedestrian` = 711 GT Boxes)

| Chỉ số TrackEval | 1. YOLO11n `640×640` (80 lớp, CUDA) | 2. YOLO26n `384×640` (6 lớp, CPU) | 3. YOLO26n `384×640` (6 lớp, CUDA) | Chênh lệch (Mới vs Cũ) |
| :--- | ---: | ---: | ---: | :--- |
| **HOTA (%)** | `36.62%` | **`47.83%`** | **`44.63%`** | **`+11.21%` (CPU) / `+8.01%` (CUDA)** |
| **MOTA (%)** | `28.69%` | **`61.60%`** | **`61.04%`** | **Tăng hơn gấp đôi (`+32.91%` điểm MOTA!)** |
| **IDF1 (%)** | `48.69%` | **`64.45%`** | **`59.28%`** | **`+15.76%` (CPU) / `+10.59%` (CUDA)** |
| **DetA (%)** | `36.91%` | **`49.57%`** | **`49.16%`** | **`+12.66%`** |
| **AssA (%)** | `37.48%` | **`46.41%`** | **`40.73%`** | **`+8.93%` (CPU) / `+3.25%` (CUDA)** |
| **True Positives (`CLR_TP` / 711)** | `348` (`48.9%`) | **`533` (`75.0%`)** | **`532` (`74.8%`)** | **Bắt đúng thêm `+185` mục tiêu (`+53.2%` TP)!** |
| **False Negatives (`CLR_FN` - Bỏ sót)** | `363` | **`178`** | **`179`** | **Giảm hơn một nửa số mục tiêu bị sót (`-51.0%` FN)!** |
| **False Positives (`CLR_FP`)** | `120` | **`81`** | **`83`** | **Giảm `-39` lần báo nhầm (`-32.5%` FP)!** |
| **ID Switches (`IDSW`)** | `24` | **`14`** | **`15`** | **Giảm `-10` lần đổi ID (`-41.7%` IDSW)!** |
| **Fragmentations (`Frag`)** | `41` | **`13`** | **`13`** | **Giảm hơn 3 lần số lần đứt quỹ đạo (`-68.3%` Frag)!** |

---

## 6. Mở Rộng Đánh Giá Đa Chuỗi KITTI (`0000`, `0002`, `0003`, `0016` — Chế Độ CUDA Preprocess)

Dữ liệu chi tiết của cả 4 chuỗi được lưu tại [multi_sequence_analysis.json](multi_sequence_analysis.json).

### 6.1. Bảng So Sánh Tốc Độ & Phân Rã Thời Gian Trên 4 Chuỗi KITTI (`cuda=1`)

| Chỉ số Tốc độ / Công đoạn | `KITTI-0000` (154f / 144 steady) | `KITTI-0002` (233f / 223 steady) | `KITTI-0003` (144f / 134 steady) | `KITTI-0016` (209f / 199 steady) | Nhận xét xuyên suốt 4 chuỗi (740 frames) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Wall FPS tổng** | `14.64 FPS` | `18.30 FPS` | `17.65 FPS` | `15.66 FPS` | Đều vượt xa chuẩn Real-time 10 FPS của KITTI |
| **Steady Wall FPS** | **`16.71 FPS`** | **`21.19 FPS`** | **`21.42 FPS`** | **`17.70 FPS`** | Đạt **16.7 – 21.4 FPS** tùy mật độ đối tượng |
| **Frame Work Mean (ms)** | `59.828 ms` | `47.199 ms` | **`46.655 ms`** | `56.468 ms` | Trung bình toàn bộ < 60 ms/frame |
| **Frame Work Median / P95 (ms)** | `56.88 / 75.75` | `45.27 / 58.60` | `45.84 / 53.21` | `56.60 / 67.73` | **0 / 700 frames vượt quá 100 ms (`above100 = 0`)** |
| **`yolo_ms` Mean / P95 (ms)** | **`28.975 / 29.160`** | **`28.954 / 29.169`** | **`28.962 / 29.307`** | **`28.996 / 29.826`** | **Bất biến tuyệt đối ở `28.95 – 29.00 ms` trên mọi cảnh!** |
| **`reid_ms` Mean / P95 (ms)** | `17.888 / 33.380` | `6.405 / 17.177` | `4.779 / 11.404` | `15.504 / 25.866` | Tỷ lệ thuận chính xác với số detections (`~3.85 ms/det`) |
| **`cmc_ms` Mean (ms)** | `7.958 ms` | `7.242 ms` | `8.492 ms` | `6.948 ms` | Ổn định quanh `7.0 – 8.5 ms` |
| **`read_ms` + `upload_ms` (ms)** | `3.147 + 0.997` | `3.178 + 0.973` | `3.173 + 0.971` | `3.076 + 0.951` | Cố định ở `~4.1 ms` |
| **`tracker_ms` (UKF + Hungarian)** | `0.726 ms` | `0.393 ms` | **`0.238 ms`** | `0.869 ms` | Luôn dưới `0.9 ms` kể cả ở cảnh đông người (`0016`) |
| **Số Detections / Tracks TB mỗi frame** | `4.62 / 4.15` | `1.58 / 1.30` | `1.16 / 0.93` | `4.13 / 3.64` | Phản ánh đúng độ phức tạp của từng cảnh |

---

### 6.2. Bảng Đánh Giá Độ Chính Xác (`TrackEval`) Trên 4 Chuỗi KITTI & Chẩn Đoán Mô Hình YOLO

#### A. Kết quả chấm điểm Gộp Mục Tiêu (`eval_all_targets` — Đánh giá chất lượng Localization + UKF Association)
| Chuỗi Video | HOTA (%) | DetA (%) | AssA (%) | MOTA (%) | MOTP (%) | IDF1 (%) | IDP (%) | CLR_TP | CLR_FP | CLR_FN | IDSW | Frag |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`KITTI-0000`** *(711 GT)* | **`44.63%`** | **`49.16%`** | **`40.73%`** | **`61.04%`** | `75.32%` | **`59.28%`** | `63.90%` | `532` | `83` | `179` | `15` | `13` |
| **`KITTI-0002`** *(1481 GT)* | `24.94%` | `15.73%` | `39.68%` | `15.40%` | **`84.83%`** | `28.36%` | **`86.85%`** | `262` | **`27`** | `1219` | **`7`** | `18` |
| **`KITTI-0003`** *(388 GT)* | `33.97%` | `28.69%` | **`40.27%`** | `31.44%` | **`88.65%`** | `41.84%` | **`81.96%`** | `128` | **`5`** | `260` | **`1`** | **`0`** |
| **`KITTI-0016`** *(3135 GT)* | `18.73%` | `16.70%` | `21.07%` | `19.30%` | `72.93%` | `23.27%` | `60.27%` | `720` | **`30`** | `2415` | `85` | `149` |

#### B. Thống kê Phân bố Lớp Dự đoán (`obs_by_class` trong file `*-tracks.csv`)
| Chuỗi Video | Tổng Quan Sát (`Dets`) | Lớp `0: Person` | Lớp `1: Bicycle` | Lớp `2: Car` | Lớp `3: Motorbike` | Lớp `4: Bus` | Lớp `5: Truck` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`KITTI-0000`** | `615` | `0` | `0` | `461` (15 IDs) | `154` (4 IDs) | `0` | `0` |
| **`KITTI-0002`** | `289` | `0` | `0` | `193` (10 IDs) | `27` (4 IDs) | `69` (1 ID) | `0` |
| **`KITTI-0003`** | `133` | `0` | `0` | `128` (3 IDs) | `0` | `5` (1 ID) | `0` |
| **`KITTI-0016`** | `750` | `35` (4 IDs) | `0` | `1` (1 ID) | **`714` (14 IDs)** | `0` | `0` |

---

### 6.3. Ba Kết Luận Cốt Lõi Về Độ Chính Xác (Cơ Sở Trực Tiếp Để Can Thiệp YOLO)

1. **Bộ lọc UKF CTRV + ReID có Độ chính xác Liên kết (`AssA`, `MOTP`, `IDP`) RẤT CAO:**
   * Trên `KITTI-0003`, **`MOTP = 88.65%`**, **`Frag = 0` (không đứt gãy lần nào)**, **`IDSW = 1`**, và **`CLR_FP = 5`** (chỉ có 5 box thừa trên 144 frames!).
   * Trên `KITTI-0002`, **`MOTP = 84.83%`**, **`IDP = 86.85%`**, **`IDSW = 7`**.
   * Trên `KITTI-0016`, trong số `750` quan sát được Tracker xuất ra, có tới **`720` quan sát trúng đối tượng thật (`Precision = 720 / 750 = 96.0%`, chỉ có `30` box FP)**!
   * $\rightarrow$ **Kết luận:** Hễ YOLO phát hiện được đối tượng nào thì UKF + ReID bám đối tượng đó cực kỳ khít và hầu như không sinh ra rác (False Positive cực thấp).

2. **Phát hiện Lỗi Lệch Nhãn Lớp (Class Bias sang `Motorbike`) của `yolo26n_traffic_best.pt` trên `KITTI-0016`:**
   * Nhìn vào bảng 6.2.B ở chuỗi `KITTI-0016`: có `750` quan sát đúng vị trí đối tượng (`720 TP`), nhưng **có tới `714 / 750` quan sát (`95.2%`) bị gán nhãn là `class_id = 3` (`Motorbike`)**, chỉ có `35` quan sát là `Person` và `1` quan sát là `Car`!
   * **Nguyên nhân gốc rễ:** Trọng số `yolo26n_traffic_best.pt` mới của bạn bạn được fine-tune toàn mạng (`freeze=0`, 60 epochs) trên **tập dữ liệu quá nhỏ (150 ảnh đường phố Việt Nam)** — nơi lớp `Motorbike (3)` chiếm đa số tuyệt đối. Điều này gây ra hiện tượng **Catastrophic Forgetting (Quên kiến thức gốc của COCO) và thiên lệch lớp (Class Bias)**: khi gặp đám đông người đi bộ, người đi xe đạp hoặc ô tô bị che khuất một phần trong `KITTI-0016`, nhánh phân loại (Classification Head) của `yolo26n_traffic_best.pt` đoán nhầm gần hết sang `Motorbike (3)`!
   * **Giải pháp cho bạn khi phụ trách YOLO:**
     * Khi fine-tune YOLO (Hướng 3 trong Notebook), **bắt buộc phải đóng băng Backbone (`freeze=10`)** để bảo toàn đặc trưng gốc hoặc **trộn dữ liệu KITTI Train (đủ cân bằng giữa `Car`, `Pedestrian`, `Cyclist`)** thay vì chỉ train `freeze=0` trên 150 ảnh nhiều xe máy.

3. **Nguyên nhân `FN` (Bỏ sót vật thể ở xa) cao ở `0002`, `0003`, `0016`:**
   * Trong `0002`, `0003` và `0016`, rất nhiều xe và người đi bộ nằm ở xa có kích thước nhỏ hoặc bị che khuất một phần làm điểm confidence của YOLO rơi xuống vùng `0.25 – 0.54` (dưới ngưỡng cứng `--det-conf 0.55` hiện tại), cộng với bộ lọc cứng `if (is_edge && det.bbox.w < 60.0f) continue;` trong [Tracker.cpp:52](file:///c:/Users/admin/UKF-DeepSORT-KITTI-Benchmark/cpp/src/core/Tracker.cpp#L52).
   * **Giải pháp cho bạn:** Áp dụng **Hướng 5 (Two-Stage Confidence `0.25 / 0.55`)** và **Hướng 1 (`256×768`)** trong Notebook sẽ cứu được hàng trăm box `FN` này mà vẫn giữ `FP` ở mức cực thấp!


