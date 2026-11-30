# Notebook Triển Khai Tối Ưu YOLO11n trên Jetson Nano

> **Ngày ghi chú:** 2026-11-28  
> **Mục tiêu:** Tăng tốc độ (FPS) và độ chính xác (Recall/Precision trên tập KITTI) cho phần **YOLO Detector** trong pipeline C++17 + TensorRT FP16 trên Jetson Nano 4GB, chuẩn bị triển khai và kiểm chứng thực tế trên board.

---

## 1. Bối cảnh & Số liệu nền (Baseline hiện tại)

* **Phần cứng / SDK:** Jetson Nano 4GB (Maxwell `sm_53`), CUDA 10.2, TensorRT 8.2.
* **Số liệu đo thực tế (`cuda-timings.csv` trên KITTI 0000, 154 frame, bật `--cuda-preprocess`):**
  * **YOLO11n (`640×640` FP16):** `~64.4 ms/frame` (chiếm **~69.5%** thời gian xử lý).
  * **ReID (`batch=1`):** `~15.5 ms/frame` trung bình (lên tới `~38.3 ms` ở frame 8–10 xe) — *do thành viên khác phụ trách tối ưu*.
  * **CMC:** `~7.9 ms/frame` (có thể ẩn hoàn toàn bằng `--cmc-overlap`).
  * **UKF + Hungarian Matching:** `~0.7 ms/frame` (`< 1%`, đã rất tối ưu).
  * **Video Read + Upload:** `~4.1 ms/frame`.

---

## 2. Các hướng can thiệp YOLO đề xuất

### Hướng 1: Đổi tỷ lệ khung hình Input (Rectangular Inference) — *Ưu tiên cao nhất*
* **Lý thuyết & Nguyên nhân:**
  * Ảnh gốc KITTI có kích thước **`1242×375`** (tỷ lệ ~3.3:1).
  * Khi ép vào letterbox vuông `640×640`, ảnh thực chỉ chiếm **`640×193`**, còn **`447` dòng pixel (~69.8% diện tích tensor)** là viền xám padding vô nghĩa `(114, 114, 114)`.
  * **Không cần huấn luyện lại (No Retraining):** Kiến trúc YOLO11 là Fully Convolutional (bất biến tịnh tiến), chỉ yêu cầu chiều cao $H$ và chiều rộng $W$ chia hết cho 32. Dùng trực tiếp file trọng số `yolo11n.pt` hiện tại để export ONNX hình chữ nhật.
* **Các cấu hình thử nghiệm (theo công thức $N = \frac{21 \times W \times H}{1024}$):**
  1. **`224×640` (`N = 2940` anchors):** Ảnh thực vẫn giữ nguyên `640×193` -> **độ chính xác giữ nguyên 100%**, FLOPs giảm còn **35%**, YOLO dự kiến giảm từ `64.4 ms` xuống **`~24 – 27 ms`**.
  2. **`256×768` (`N = 4032` anchors):** Ảnh thực tăng lên `768×232` (nét hơn 20%), FLOPs chỉ bằng **48%** so với `640×640` -> **tăng Recall vật thể nhỏ ở xa**, YOLO dự kiến **`~32 – 36 ms`**.
  3. **`288×960` (`N = 5670` anchors):** Ảnh thực `960×290` (~0% padding thừa), khớp cấu hình tham chiếu Python gốc -> **bắt xe/người ở xa tốt nhất**, YOLO dự kiến **`~44 – 48 ms`**.

---

### Hướng 2: Tối ưu hàm Decode `[1, 84, N]` trong C++ (`YoloDetector::postprocess`)
* **Vấn đề hiện tại ([YoloDetector.cpp](src/models/YoloDetector.cpp)):**
  * Tensor đầu ra có layout channel-first `[1, 84, N]`. Vòng lặp ngoài chạy theo anchor `i` (`0 -> N`), vòng lặp trong quét cả `80` lớp COCO (`c = 0 -> 79`) với bước nhảy `N * 4 bytes` (~33.6 KB cho `N=8400`, vượt L1 Data Cache 32 KB của ARM Cortex-A57), gây L1 Cache Miss liên tục (~672,000 lần đọc/frame) và copy thừa ~2.82 MB GPU→CPU mỗi frame.
* **Các mức tối ưu (từ dễ đến sâu):**
  * **Mức 1 — Early-Exit theo 2 lớp mục tiêu (Ưu tiên làm trước trong C++, giữ nguyên toán học 100%):**
    * Chỉ giữ các lớp mục tiêu (`0: Person`, `2: Car`). Do điều kiện lọc yêu cầu `(max_cls == 0 || max_cls == 2) && max_score >= conf_thresh_`, ta đọc trước đúng 2 giá trị `s0 = output[4*N + i]` và `s2 = output[6*N + i]`.
    * Nếu `s0 < conf_thresh_ && s2 < conf_thresh_` (~99–99.5% số anchor) -> **`continue;` bỏ qua ngay**, không đọc 78 lớp còn lại và không đọc `cx, cy, w, h`.
    * Chỉ khi `s0 >= conf_thresh_` hoặc `s2 >= conf_thresh_` mới quét nốt 78 lớp còn lại để xác nhận `argmax` toàn cục. Giảm ~97% số lần đọc RAM ở bước decode.
  * **Mức 2 — Đảo chiều vòng lặp (Loop Interchange + ARM NEON):** Nếu sau này cần quét nhiều lớp, duyệt `c` ở ngoài, `i` ở trong trên 2 mảng tạm `max_score[N]`, `max_cls[N]` để truy cập bộ nhớ tuần tự, tận dụng Hardware Prefetcher và vector hóa ARM NEON (`-mcpu=cortex-a57`).
  * **Mức 3 — CUDA Decode Kernel:** Chỉ cân nhắc nếu `YOLO/decode_NMS` vẫn > 2–3 ms sau khi đã kết hợp Hướng 1 + Mức 1; dùng kernel GPU lọc box vượt ngưỡng và `atomicAdd` ra buffer nhỏ vài KB rồi mới copy về CPU chạy NMS.

---

### Hướng 3: Cắt tỉa Head từ 80 lớp COCO xuống đúng lớp mục tiêu (Fine-tuning KITTI)
* **Vấn đề:**
  * Trọng số COCO gốc chia nhỏ phương tiện (`car=2`, `motorcycle=3`, `bus=5`, `truck=7`). Xe SUV/Van/bán tải trong KITTI dễ bị đoán `truck > car`, dẫn tới bị hàm `postprocess()` loại bỏ hoàn toàn (gây FN / IDSW).
  * Góc nhìn camera hành trình KITTI (`1242×375`) có nhiều xe bị cắt ở mép ảnh và vật thể nhỏ ở xa khác với phân phối ảnh COCO.
  * Head 80 lớp tốn băng thông tính toán & copy `[1, 84, N]`.
* **Giải pháp (Phương án A — Fine-tune KITTI với `nc=2` hoặc `nc=3`):**
  * Dùng Transfer Learning từ `yolo11n.pt`, thay Head cuối xuống `2` lớp (`Car`, `Pedestrian`) hoặc `3` lớp (`Car`, `Pedestrian`, `Cyclist`).
  * **3 quy tắc bắt buộc khi Fine-tune KITTI:**
    1. **Split Train/Val theo Sequence** (tuyệt đối không split ngẫu nhiên theo frame để tránh data leakage).
    2. **Xử lý nhãn `DontCare`:** Tô che (màu `114`) các vùng `DontCare` không giao với nhãn thật hoặc bỏ qua vùng đó trong loss để model không bị phạt oan và mất khả năng bắt xe ở xa.
    3. **Train đồng bộ tỷ lệ chữ nhật:** Bật `rect=True` và `imgsz` khớp kích thước deploy (ví dụ `768` với `rect=True` cho engine `256×768`).
  * **Đồng bộ C++:** Đọc động `num_classes = output_shape[1] - 4` từ engine và chuẩn hóa mapping `class_id` trong `YoloDetector::postprocess()` về quy ước chung (`0: Pedestrian`, `2: Car`) để không phải sửa `Tracker`, `UKF`, `MOT/KITTI writer`.
* **Lợi ích:** Output tensor thu gọn từ `[1, 84, N]` $\rightarrow$ `[1, 6, N]` (giảm ~14 lần băng thông classification), hết lỗi nhầm `Car/Van/Truck`, tăng Recall/Precision và làm bbox ổn định hơn cho UKF & ReID.

---

### Hướng 4: Tinh chỉnh kiến trúc YOLO11n (Neck / Head) *(Tạm thời bỏ qua ở đợt triển khai đầu)*
* Cân nhắc sau khi đã chốt xong Hướng 1, 2, 3, 5 (ví dụ cắt nhánh $P_5$ hoặc thay `C2PSA` bằng khối thuần Conv để tránh `Transpose`/`Softmax` trên TensorRT 8.2, hoặc đổi sang $P_2$–$P_3$–$P_4$ để tăng Recall người đi bộ).

---

### Hướng 5: Hai ngưỡng tin cậy (Two-Stage Confidence kiểu ByteTrack + UKF)
* **Vấn đề hiện tại:** [main.cpp](main.cpp) đang đặt `--det-conf 0.55`. Các xe/người bị che khuất một phần hoặc ở xa thường có score rơi xuống `0.25 – 0.55` nên bị `YoloDetector` cắt bỏ, khiến UKF mất quan sát và dễ đứt track (FN / IDSW). Nếu hạ thẳng `--det-conf` xuống `0.25`, [ReidExtractor.cpp](src/models/ReidExtractor.cpp) sẽ chạy trích xuất ReID cho cả các box nhiễu điểm thấp, gây chậm và làm bẩn feature của track.
* **Cơ chế phối hợp 3 module (`YOLO → ReID → Tracker`):**
  1. **YOLO (`YoloDetector`):** Cho phép xuất detection từ ngưỡng thấp `conf_low = 0.25` (nếu dùng Early-Exit ở Hướng 2 thì lọc theo `conf_low`). Chia thành `D_high` ($\ge 0.55$) và `D_low` ($[0.25, 0.55)$).
  2. **ReID (`ReidExtractor`):** **Chỉ trích xuất ReID cho `D_high`**; bỏ qua hoàn toàn `D_low` $\rightarrow$ **0 ms phát sinh cho ReID**, đồng thời tránh trích xuất feature nhiễu từ ảnh bị che khuất.
  3. **Tracker ([Tracker.cpp](src/core/Tracker.cpp)):**
     * **Ghép chính (Cascade + IoU):** Chạy trên `D_high` với đầy đủ ReID Cosine + UKF Mahalanobis.
     * **Ghép cứu hộ (Rescue):** Lấy các track **đã confirmed** còn dư ghép với `D_low` chỉ bằng **IoU + Mahalanobis Gate của UKF**. Khi khớp, gọi `track->update(det.bbox, {}, img_w, img_h)` (truyền feature rỗng `{}` để cập nhật quỹ đạo UKF mà vẫn giữ nguyên vector ngoại hình ReID sạch cũ).
     * **Khởi tạo track mới:** Chỉ tạo track mới từ `D_high` còn dư (`det.conf >= 0.55`); các box `D_low` không ghép được sẽ bị hủy $\rightarrow$ không sinh track rác (False Positive).

---

## 3. Kế hoạch sửa Code & Triển khai ngày mai (Checklist)

### Bước A: Mở khóa kích thước động cho YOLO trong C++ (hỗ trợ mọi `.engine` chữ nhật & nhiều số lớp)
Các file cần kiểm tra và cập nhật:
1. **[include/models/TrtEngine.hpp](include/models/TrtEngine.hpp) & [src/models/TrtEngine.cpp](src/models/TrtEngine.cpp):**
   * Bổ sung getter đọc shape thực tế từ TensorRT engine (`input_shape()`, `output_shape()` hoặc `getBindingDimensions`) để `YoloDetector` tự nhận diện `[1, 3, H, W]` và `[1, C+4, N]`.
2. **[include/models/YoloDetector.hpp](include/models/YoloDetector.hpp) & [src/models/YoloDetector.cpp](src/models/YoloDetector.cpp):**
   * Bỏ hardcode `640` và `8400` (`input_w_`, `input_h_`, `num_anchors_`, `num_classes_` đọc động từ engine khi khởi tạo).
   * Cập nhật `postprocess()` với tối ưu **Early-Exit** khi quét các lớp COCO.
3. **[include/models/CudaPreprocess.hpp](include/models/CudaPreprocess.hpp) & [src/models/CudaPreprocess.cu](src/models/CudaPreprocess.cu):**
   * Truyền `dst_w`, `dst_h` vào `cuda_yolo()` và `yolo_kernel()` thay vì hardcode `640*640`.
   * Tính lại grid size trong `cuda_yolo()`: `int total = dst_w * dst_h; int blocks = (total + 255) / 256;`.
4. **[tests/cuda_preprocess_tests.cpp](tests/cuda_preprocess_tests.cpp):**
   * Cập nhật lời gọi `cuda_yolo` nếu chữ ký hàm thay đổi và bổ sung test cho kích thước chữ nhật (ví dụ `640×224` hoặc `768×256`).

### Bước B: Export ONNX & Build TensorRT Engine trên Jetson Nano
1. Trên máy tính (Python):
   ```python
   from ultralytics import YOLO
   model = YOLO("yolo11n.pt")
   # Xuất thử 2 cấu hình để so sánh FPS & độ chính xác:
   model.export(format="onnx", imgsz=(224, 640), opset=11, simplify=True)
   # Đổi tên thành yolo11n_224x640.onnx
   model.export(format="onnx", imgsz=(256, 768), opset=11, simplify=True)
   # Đổi tên thành yolo11n_256x768.onnx
   ```
2. Chuyển file `.onnx` sang Jetson Nano và build engine FP16:
   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=../weights/yolo11n_224x640.onnx --saveEngine=../weights/yolo11n_224x640_fp16.engine --fp16
   /usr/src/tensorrt/bin/trtexec --onnx=../weights/yolo11n_256x768.onnx --saveEngine=../weights/yolo11n_256x768_fp16.engine --fp16
   ```

### Bước C: Benchmark đối chứng trên Jetson Nano
* Chạy lại bộ test `core_tests`, `cuda_preprocess_tests`, `portable_tests`.
* Chạy benchmark trên `kitti_0000.mp4` với `--cuda-preprocess --cmc-overlap` cho cả 3 engine (`640×640`, `224×640`, `256×768`) và đối chiếu `steady_wall_fps`, `yolo_ms`, số lượng tracks và điểm MOTA/HOTA/IDF1.

