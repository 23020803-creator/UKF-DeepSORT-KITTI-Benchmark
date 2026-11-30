# Triển khai C++ cho Jetson Nano

Cập nhật 2026-11-08. Chỉ sửa C++/CUDA/build; giữ YOLO11n và unified ReID. Chưa có kết quả FPS/HOTA/IDF1 mới trên Nano. Người dùng sẽ chạy các lệnh trên board vì hiện chưa kết nối SSH.

## Đã triển khai trong code

- Recovery dùng snapshot chỉ số track, không xóa danh sách đang dùng để ánh xạ. Dùng ngưỡng IoU cấu hình để loại cặp không giao nhau; recovery hình học không cập nhật appearance từ cặp chưa được ReID xác nhận.
- Truyền n_init/max_age vào Track; n_init=1 xác nhận ngay. Soft reboot reset cả cross-covariance của các chiều quan sát, ghi last_bbox sau correction. Kiểm tra bbox/confidence hữu hạn, clip hai góc; crop dùng floor/ceil và xóa feature cũ.
- Feature phải đủ 256 chiều, hữu hạn, norm khác 0; feature lỗi để rỗng. Hungarian từ chối ma trận ragged/non-finite; assignment gate class/threshold/NaN trước giải, thay set bằng mask.
- Bỏ giới hạn 1242x375 và sentinel -1000 khỏi UKF/Mahalanobis. Dùng cùng noise vị trí 0.03*h. Observation XYAH tuyến tính cho phép correction trực tiếp, LDLT thay inverse và covariance Joseph; prediction vẫn dùng sigma CTRV. Đây là thay đổi mô hình quan sát, cần đánh giá lại ở biên ảnh.
- CMC truyền đầy đủ covariance J*P*J^T; velocity theo biến đổi không gian, gamma là log-height rate nên không nhân spatial scale. Reset khi kích thước frame đổi; kiểm finite/inliers, đổi affine về tỷ lệ resize thực.
- TensorRT single-owner, kiểm file/runtime/context/CUDA/enqueue/sync. Chỉ nhận explicit batch, một profile, một input/output execution FP32 linear trên device. Kiểm shape chính xác, capacity theo số phần tử, không nhân -1; log binding metadata. Inference lỗi dừng chương trình với exit code khác 0.
- ReID micro-batch cùng frame, profile min batch=1, shape thực/batch tail và mapping slot->detection. Preallocate device buffers tới max profile, host buffers theo batch yêu cầu. Batch 1 mặc định; từ chối batch vượt profile. Không tự ghi đè engine.
- CUDA 10.2/sm_53: upload frame BGR có stride một lần, YOLO letterbox/RGB/CHW và ReID crop/resize/ImageNet trên device; ghi trực tiếp input TensorRT. CPU preprocess giữ làm reference. CUDA opt-in: bilinear float có thể khác OpenCV fixed-point, cần kiểm parity và chấm tracking trước khi dùng chính thức.
- CMC overlap opt-in: task chỉ đọc frame bất biến, join trước tracker/draw/read frame kế tiếp. Chưa triển khai queue nhiều frame.
- NVTX ranges cho read/upload/CMC/YOLO/ReID/preprocess/infer/copy/enqueue/decode/tracker/output; CSV module wall time, warmup và wall throughput riêng. Tắt vẽ mặc định, log mỗi 30 frame, giới hạn history theo ID đang hiển thị.
- Xuất CSV có class, MOT 10 cột tách Car/Person (frame 1-based) và KITTI tracking 2D (frame 0-based, bbox XYXY, trường 3D unknown). Confidence hiện là placeholder 1.0 từ TrackResult. Video phải khớp frame order với ground truth.
- Build theo vị trí script, JOBS mặc định 2, liên kết cudart/Threads; CUDA translation unit dùng C++14, host C++17. Thiếu TensorRT khi được yêu cầu sẽ báo lỗi thay vì chạy dummy.

## Chạy trên Nano

Từ thư mục cpp, build vào thư mục mới để giữ binary baseline cũ:

```bash
BUILD_DIR="$PWD/build-nano-optimized" bash build.sh -DENABLE_TENSORRT=ON -DENABLE_CUDA_PREPROCESS=ON -DENABLE_NVTX=ON
(cd build-nano-optimized && ctest --output-on-failure)
./build-nano-optimized/ukf_deepsort ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_fp16.engine --timings baseline.csv --tracks baseline-tracks.csv --kitti baseline-kitti.txt
./build-nano-optimized/ukf_deepsort ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_fp16.engine --cuda-preprocess --timings cuda.csv --tracks cuda-tracks.csv --kitti cuda-kitti.txt
```

Nếu chỉ build CPU preprocess, đặt ENABLE_CUDA_PREPROCESS=OFF; inference vẫn chạy TensorRT GPU. `--det-conf`, `--nms`, `--cosine`, `--iou` cấu hình ngưỡng; `--opencv-threads` dùng để đo tranh chấp CPU khi overlap. `--draw` chỉ vẽ vào frame, không mở cửa sổ. `--no-cmc` dành cho ablation camera cố định, không mặc định tắt trên KITTI. `--fps` là FPS nguồn cho dt UKF; mặc định CAP_PROP_FPS, fallback 10 và cảnh báo. Camera có timestamp không đều vẫn cần dt theo timestamp trong bước tiếp theo.

Engine batch mới: lấy đúng tên input từ binding log/ONNX metadata, dùng tên file đầu ra mới. Phải thay INPUT_NAME bằng tên thật:

```bash
bash scripts/build_reid_engine.sh ../weights/unified/unified_reid.onnx ../weights/unified/unified_reid_b8_fp16.engine INPUT_NAME 4 8
./build-nano-optimized/reid_batch_tests ../weights/unified/unified_reid_b8_fp16.engine 4
./build-nano-optimized/ukf_deepsort ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_b8_fp16.engine --cuda-preprocess --reid-batch 4 --cmc-overlap --timings batch4.csv --tracks batch4-tracks.csv --kitti batch4-kitti.txt
```

Script dùng workspace 512 MiB để giảm áp lực RAM; nếu build thất bại cần kiểm log/RAM rồi điều chỉnh workspace/profile. Chưa tạo engine mới ở Windows. So batch 1 và batch 4 trên cùng engine dynamic để tách lợi ích batching khỏi khác biệt engine build.

So CPU/CUDA/overlap trên cùng artifact, lưu mỗi lượt vào thư mục mới:

```bash
BINARY=./build-nano-optimized/ukf_deepsort bash scripts/benchmark.sh ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_fp16.engine runs-batch1
REID_BATCH=4 BINARY=./build-nano-optimized/ukf_deepsort bash scripts/benchmark.sh ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_b8_fp16.engine runs-batch4
nsys profile --trace=cuda,nvtx,osrt --output nano-trace ./build-nano-optimized/ukf_deepsort ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_fp16.engine --cuda-preprocess --log-every 0
```

Nsight phải có trên board; kiểm `nsys --help` theo phiên bản JetPack. Benchmark thường chạy riêng với trace vì profiling có overhead. Manifest lưu hash binary/video/engines, revision và nvpmodel. Ghi thêm nhiệt độ/clock/RAM bằng tegrastats trong bài chạy dài; giữ cùng power mode, dữ liệu và config.

## Diễn giải timing

`frame_work_ms` gồm read/upload/xử lý/output tracking/draw, chưa gồm ghi chính dòng timing CSV và log console. `wall_fps` gồm vòng chạy/read/output/log/flush, không gồm model initialization; warmup vẫn nằm trong tổng. `steady_wall_fps` loại N frame đầu (mặc định 10), vẫn gồm flush và lần read EOF cuối. `init_ms` ghi riêng. Clip ngắn không thay bài kiểm thermal dài.

Khi overlap, cmc_ms là thời gian task CMC, cmc_wait_ms là phần chờ sau ReID; không cộng cmc_ms vào các stage tuần tự. NVTX CPU range quanh CUDA preprocess đo thời gian submit; đọc GPU kernels trên timeline Nsight. Upload hoàn thành trước hai engine; infer đồng bộ trước khi đọc feature và tái dùng buffer/frame.

## Kiểm chứng và phần còn lại

- PASS trên Windows: portable_tests bằng g++ C++17, bbox/feature/ownership và 1.000 assignment chữ nhật so oracle vét cạn, gồm kiểm tra input solver lỗi; cú pháp ba script bash; git diff --check.
- PASS kiểm tra cú pháp toàn bộ source C++ và test host bằng g++ với `-Wall -Wextra -pedantic -Werror`, dùng header upstream OpenCV 4.1.1/Eigen 3.3.7. Đây là nhánh không định nghĩa USE_TENSORRT, không phải link/run toàn ứng dụng. Header tải chỉ phục vụ kiểm tra, nằm trong thư mục bị gitignore.
- core_tests đã có các ca lifecycle/recovery/UKF SPD/gating/CMC covariance/linear correction nhưng chưa chạy vì thiếu thư viện OpenCV để link. cuda_preprocess_tests cần CUDA; reid_batch_tests cần engine dynamic thật. Chưa coi các test này là PASS trên Nano.
- Chưa xác nhận build TensorRT/CUDA trên Nano, chưa đo FPS/peak RAM/thermal mới hoặc chấm HOTA/IDF1/MOTA. CUDA/batch/overlap chưa bật mặc định.
- Chưa làm high/low association, lazy ReID, CUDA NMS/optical flow, queue/pinned-memory tuning, Google Benchmark, noise theo dt biến thiên hoặc tuning chất lượng. Các bước này phụ thuộc profiling/validation. Các sửa lỗi nền đã đổi hành vi tracking; cần đối chiếu binary cũ và GT.
- Python, audit training và fine-tuning vẫn hoãn theo phạm vi đã thống nhất.

API tham chiếu: [NVIDIA TensorRT 8.2.5 Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-825/pdf/TensorRT-Developer-Guide.pdf).
