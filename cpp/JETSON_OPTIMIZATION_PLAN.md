# Phương án tối ưu đồng bộ UKF–DeepSORT trên Jetson Nano

Ngày: 2026-11-08. Trạng thái: thiết kế để triển khai, chưa sửa mã thực thi, chưa benchmark Nano.

Tiến độ mã nguồn và lệnh chạy: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). Chỉ nghiệm thu giai đoạn khi có kết quả kiểm thử/đo tương ứng.

## 0. Baseline triển khai đã được người dùng cung cấp

Thông tin từ PROJECT_CPP_MIGRATION_SUMMARY.md và xác nhận trực tiếp trong hội thoại. Đây là bằng chứng do người dùng cung cấp từ board, không phải phép đo mới của lượt rà soát trên Windows. Các phần dưới nếu còn nhắc tới việc audit Python là lịch sử rà soát/tham khảo, không là điều kiện chặn triển khai C++.

- Phạm vi hiện tại: chỉ tối ưu runtime/source/build trong cpp và engine TensorRT liên quan. Hoãn sửa Python, training notebook, converter và wrapper đánh giá; công cụ đánh giá độc lập có thể dùng để chấm output C++ mà không sửa pipeline Python.
- Board: Jetson Nano Developer Kit B01, RAM 4GB, JetPack4.6.x/L4T32.7.x, Ubuntu18.04.6 aarch64, CUDA10.2, cuDNN8.2, TensorRT8.2.1 theo tài liệu.
- Model đã chọn: YOLO11n FP16 và Unified ReID FP16. YOLO26 đã từng parse thất bại trong quá trình migration; không đưa việc đổi về YOLO26/đổi model vào tối ưu đợt đầu.
- YOLO: input images, float32 NCHW [1,3,640,640], RGB [0,1]; output output0, float32 [1,84,8400], kênh cx/cy/w/h + 80 scores. Decoder hiện tại khớp cấu hình người dùng xác nhận. Giữ runtime guard về shape/dtype/capacity; không coi model mismatch là lỗi đang tồn tại của engine này.
- ReID: ONNX input ['batch',3,128,128], output ['batch',256]. Engine hiện chạy batch1 và chưa có profile mở rộng batch theo xác nhận. Không chỉ đổi C++ sang B>1 với engine hiện tại. Khi thử micro-batch, build engine mới có tên riêng với profile rõ, giữ engine batch1 để đối chứng; xác minh input name/dtype/profile thực trong metadata.
- Lệnh baseline chạy từ cpp: `./build/ukf_deepsort ../weights/kitti_0000.mp4 ../weights/yolo11n_fp16.engine ../weights/unified/unified_reid_fp16.engine`.
- Lượt chạy báo cáo: 154/154 frame, FPS được main báo 7.90538, frame đầu 1813ms, các frame ví dụ sau khoảng 124–125ms. Bảng tài liệu ước lượng ReID 50–55ms, YOLO40–45ms, CMC18–20ms, decode10–12ms, UKF/matching<1ms. Cần đo lại cùng phạm vi và warm-up trước khi suy ra nút thắt định lượng.
- Chưa có kết quả HOTA/IDF1/MOTA C++ đã chấm kèm log trong tài liệu; chạy hết 154 frame chưa chứng minh không leak/race hoặc correctness mọi tình huống. Không gọi baseline FPS hiện tại là full end-to-end: main đặt timer sau cap.read và dừng trước draw/log.
- Log minh họa Frame2 có confirmed results trong khi code hiện hits=1/n_init=3: cần đối chiếu source/build/config trên board nếu tái lập lệch, không tự coi log và source Windows là cùng revision. Điều này không phủ nhận kết quả chạy người dùng báo cáo.

Ưu tiên thực hiện: bảo vệ correctness + profiling C++ trên hai engine đang có -> CUDA preprocessing/shared frame -> ReID micro-batch engine mới + wrapper profile -> CMC overlap -> tuning association có kiểm chứng. UKF/Hungarian tối ưu tốc độ sau nếu phép đo xác nhận vẫn dưới 1ms; sửa lỗi tính đúng của chúng vẫn ưu tiên cao. Các dự báo 20–30+ FPS hoặc tiết kiệm 35–45ms trong summary là mục tiêu/giả thuyết, chưa phải cam kết kết quả.

## 1. Quyết định chính

Giữ C++ làm runtime trên Nano; sửa Python/training nằm ngoài phạm vi hiện tại. GPU chạy TensorRT YOLO/ReID và các kernel tiền xử lý ảnh; CPU giữ điều phối trạng thái, UKF double, association và Hungarian. CMC khởi đầu trên CPU để chồng lấp với inference; chỉ chuyển optical flow sang GPU nếu profiling toàn hệ chứng minh có lợi.

Mục tiêu là tăng FPS hoàn chỉnh đồng thời cải thiện chất lượng tracking trên cùng dữ liệu, cùng giao thức. Chưa có số đo hợp lệ để cam kết 30/60 FPS hoặc một mức HOTA cụ thể. Các con số trong development_plan.md là mục tiêu cũ, không phải baseline Nano đã xác minh.

Chọn cấu hình thắng theo: FPS end-to-end tăng, HOTA tăng và IDF1 không giảm so với baseline đúng; kiểm tra riêng Car/Pedestrian, FP/FN và IDSW để tránh tổng điểm che sự suy giảm một lớp. Nếu chưa có cấu hình cùng cải thiện, giữ các lựa chọn Pareto và tiếp tục thí nghiệm, không tuyên bố đã đạt cả hai mục tiêu. Ngưỡng giảm chấp nhận được và FPS/latency tuyệt đối phải được chốt theo yêu cầu ứng dụng sau baseline.

## 2. Phạm vi rà soát và giới hạn bằng chứng

- Đọc lại OPTIMIZATION_NOTES.md; toàn bộ header/source trong cpp, main, CMakeLists, build.sh, README; đối chiếu src, evaluation, tools và các code cell notebook train/export ReID.
- Xem cả hai bản C++ nằm trong weights; CMake hiện chỉ lấy source trong cpp/src và cpp/main.cpp. weights/Hungarian.cpp trùng nội dung bản đang build; weights/main.cpp là bản khác, không được tự động dùng. Không xóa bản nào trong lượt lập kế hoạch.
- Các thư mục core/models/utils/scripts không cung cấp thêm source Python/C++ trong lần liệt kê hiện tại; không coi đường import cũ core.yolo_detector trong test_yolo_fps.py là runtime đang tồn tại.
- Dataset ảnh/nhãn, trọng số nhị phân và kết quả đánh giá cũ không được coi như source để sửa. Chưa chạy hết dữ liệu, chưa kiểm định các báo cáo cũ hay kiểm toán toàn bộ thư viện bên thứ ba.
- Engine .engine nằm trên board người dùng; không thấy trong weights Windows hiện tại. Chấp nhận contract YOLO/batch1 ReID đã cung cấp ở mục 0, đồng thời thêm guard/runtime metadata vào C++ khi triển khai.
- Đã biết Nano B01 4GB và stack ở mục 0. Exact package/build revision, codec/resolution/FPS video thực tế, power/thermal telemetry cần ghi theo lượt benchmark; không yêu cầu lại thông tin người dùng đã xác nhận.

## 3. Những phát hiện toàn hệ bổ sung cho ghi chú

| Mã | Bằng chứng trong repo | Hệ quả / hành động |
|---|---|---|
| SYS-01 | cpp/README ghi JetPack 5.x; kế hoạch cũ đề xuất INT8 | Khóa SDK Nano JetPack 4.6.x và đường FP16/FP32; không thiết kế theo TensorRT/CUDA mới hoặc Tensor Core/DLA |
| SYS-02 | Python detector 960x288, NMS 0.30; C++ 640x640, NMS 0.45; association/clamp/CMC cũng khác | Điểm Python không chứng minh chất lượng C++; tạo config/manifest và fixture chung |
| SYS-03 | Python tracker gom matched_v1 qua các level rồi mới cập nhật unmatched | Hoãn sửa Python; kiểm invariant một-một trực tiếp bằng fixture C++ |
| SYS-04 | Python UKF initiate ghi phương sai vận tốc vào self.ukf.P rồi gán đè bằng covariance có phần vận tốc zero | Hoãn sửa Python; test moment/covariance C++ độc lập, không coi Python là oracle |
| EVAL-01 | kitti_to_mot gộp Van/Truck thành Car, ép visibility=1; run_trackeval đổi class rồi dùng MotChallenge2DBox | Không gọi điểm này là KITTI chuẩn. Ưu tiên Kitti2DBox với nhãn gốc và chính sách ignore chính thức; giữ custom protocol riêng nếu cần |
| EVAL-02 | Converter tạo frame+1 nhưng không chép/link ảnh; seqinfo cố định ảnh/đuôi; loader lấy frame từ filename | Kiểm tra liên kết ảnh–GT và convention frame; lấy metadata thực, reader native KITTI hoặc manifest rõ |
| EVAL-03 | C++ main chưa có reader sequence/result writer phục vụ đánh giá; FPS bỏ decode/draw/log | Bổ sung runner offline, writer, counters và đo end-to-end |
| MODEL-01 | Notebook ReID có fallback dataset xe, PID suy từ filename/folder, quét ảnh đệ quy; checkpoint best là epoch cuối | Hoãn training/data audit, giữ hai model đã deploy; chỉ xác minh engine và output C++ trong đợt hiện tại |
| VIS-01 | C++ trajectories giữ map mọi ID, không xóa ID đã biến mất | Prune theo active IDs/TTL và reset sequence; output worker không giữ slot vô hạn |
| BUILD-01 | CMake chỉ CXX, glob *.cpp, không có kernel .cu; thiếu CUDA libraries trong target_link_libraries | Thêm target CUDA, liên kết cudart đúng, kiểm thử build/link SDK thực; không chỉ bật define |

Trong TrackEval upstream, MOT class 12 là reflection, không tương đương trực tiếp KITTI DontCare. Cách ignore/distractor của hai adapter khác nhau; remap Car thành pedestrian không tự biến wrapper hiện tại thành evaluator KITTI đúng. Cần pin phiên bản evaluator và kiểm thử tình huống ignore nhỏ trước khi so điểm.

## 4. Nền phần cứng, SDK và mô hình

### 4.1. Cấu hình đích

- Jetson Nano Maxwell có compute capability 5.3. Dùng JetPack 4.6.x tương thích board; ví dụ stack JetPack 4.6.6/L4T 32.7.6 kế thừa CUDA 10.2, TensorRT 8.2. Xác minh package thực trên thiết bị trước build.
- FP32 làm tham chiếu; thử TensorRT FP16 cho YOLO/ReID. Nano không có đường tăng tốc TensorRT INT8 như kế hoạch dành cho Xavier/Orin; không chuyển XML INT8 OpenVINO thành một hứa hẹn tăng tốc Nano.
- Không giả định hỗ trợ API TensorRT 10, enqueueV3, CUDA mới, DLA, Tensor Core hoặc OpenCV CUDA có sẵn. Dùng API phù hợp SDK đang cài, đo runtime qua capability probes.
- NVCC 10.2 liệt kê tới C++14 cho CUDA source: giữ .cu ở CUDA C++14 và host .cpp ở C++17 nếu toolchain cho phép; interface kernel dùng POD C++14, không kéo Eigen/Tracker/C++17-only headers vào .cu.
- Mỗi engine có manifest: ONNX hash, input/output names/shapes/dtypes/formats, class mapping, decoder contract, normalization, opset/exporter, SDK/GPU, precision, batch profile, workspace cap. Build engine trên Nano đích hoặc môi trường tương thích đã chứng minh; không copy engine desktop rồi mặc định dùng được.

### 4.2. Detector: quyết định bằng dữ liệu

Giữ YOLO11n 640x640 đã xác nhận làm baseline cố định của đợt đầu. Shape/layout/dtype không còn là câu hỏi mở về engine đang dùng. Thử hình chữ nhật như 640x192, 768x256, 960x288 chỉ là thí nghiệm sau, cần engine/decoder tương ứng và kiểm chứng recall vật thể nhỏ; không bắt buộc để triển khai CUDA.

Không dùng Python YOLO26 INT8 960x288 làm baseline tốc độ/chất lượng của C++ YOLO11 FP16 640x640. So trước/sau trên chính hai engine người dùng đã deploy, cùng video/threshold và revision; shape metadata dùng để xác thực decoder và kiểm soát buffer.

### 4.3. ReID

ONNX dynamic batch đã được người dùng xác nhận, còn engine hiện hoạt động batch1. Giữ engine này cho baseline; micro-batch cần engine mới có min/opt/max profile rõ, wrapper đặt binding shape trước enqueue và buffer theo shape thực. Không cần huấn luyện lại hoặc sửa Python runtime để thực hiện thay đổi này. Kiểm tra graph output có L2 để quyết định chuẩn hóa host, không suy luận chỉ từ notebook.

Thử B=1,2,4,8 theo RAM và latency; không cần nạp bốn engine cùng lúc. Batch cuối dùng dynamic shape hợp lệ hoặc padding trong engine static, giữ slot->detection mapping và bỏ output padding. Không gom crop từ nhiều frame chỉ để đạt batch đầy.

## 5. Hợp đồng dữ liệu chung bắt buộc

| Kiểu/API dự kiến | Hợp đồng |
|---|---|
| FrameMeta | sequence_id, source_frame_id, source_timestamp, monotonic_capture_time, width/height, dt nguồn, config/model hash |
| FrameSlot | owner, generation, host image immutable, device pointer+pitch+format, CUDA completion events, reference/lifetime |
| LetterboxTransform | kích thước gốc/input, resize/pad thực, hàm đổi hai góc về ảnh gốc |
| DetectionBatch | stable detection_id, bbox TLWH trong ảnh gốc, confidence/class, feature_index, feature_valid; không di chuyển bbox sang hệ input |
| FeatureBatch | buffer N x 256 liên tục, dtype, valid mask, normalization contract, slot->detection_id; lifetime rõ khi trả về CPU |
| CmcResult | from_frame_id, to_frame_id, H kiểu double, valid/quality, inlier count/ratio/residual |
| Projection | projected mean, innovation covariance/factorization, state_generation và noise_config_version |
| InferenceTicket | status, frame/slot id, event hoàn tất, shape/profile, owner buffers; output chỉ đọc sau completion |
| TrackResult | source frame, class, track_id, bbox hợp lệ, observed/predicted flag, confidence có định nghĩa |

Không copy toàn feature theo các subset matching: dùng indices/views vào DetectionBatch và FeatureBatch. Track chỉ sở hữu smooth_feature cần giữ qua frame. Khi prune/sort/batch không dùng vị trí vector thay cho detection_id nếu thứ tự đã đổi.

Lỗi input/engine/crop/feature/CMC có status khác frame hợp lệ không có đối tượng. Không dùng vector 0 hoặc output frame cũ để giả thành observation mới. Covariance/feature không hữu hạn phải bị chặn ở ranh giới trước min/max hoặc solver.

## 6. Pipeline CPU–CUDA đề xuất

```text
Capture / KITTI reader
          |
   FrameSlot + metadata + queue có giới hạn
          |
          +--> CPU CMC: frame trước đã xử lý -> frame hiện tại --> H + quality --+
          |                                                                  |
          +--> upload ảnh gốc một lần / lấy surface tương thích                |
                 |                                                           |
                 +--> CUDA letterbox + BGR/RGB + /255 + CHW                     |
                 |       -> TensorRT YOLO -> decode/filter -> detection list    |
                 |                                                           |
                 +--> CUDA crop/resize/normalize các ROI từ ảnh gốc trên GPU    |
                         -> TensorRT ReID micro-batch -> features + valid mask -+
                                                                             |
                                 tracker owner: predict/associate/update theo thứ tự
                                                                             |
                                       result writer / output snapshot -> render
```

Ở phiên bản đầu, NMS CPU trên candidate đã lọc, UKF/Hungarian CPU double. Khi GPU decode/filter có lợi, chỉ copy candidate/feature nhỏ về CPU; GPU NMS chỉ là bước sau nếu NMS CPU thực sự chiếm đáng kể. Không đặt UKF 8x8 và Hungarian lên GPU mặc định vì launch/sync và contention có thể lớn hơn phần tính.

Khởi đầu một inference stream dùng chung theo thứ tự YOLO -> ReID, cùng một frame device buffer; CPU CMC chạy song song với nhánh GPU. Chỉ thêm upload stream khi pinned/memory benchmark và capability cho thấy overlap có lợi; dùng event thay cho đồng bộ toàn device. Nhiều context/stream GPU không là yêu cầu bắt buộc.

### 6.1. Các điểm đồng bộ chính xác

1. Capture không sửa ảnh sau khi bàn giao slot; CMC, upload và render có ownership độc lập.
2. YOLO preprocess chờ ảnh upload/surface sẵn sàng; inference chờ tensor input cùng stream/event.
3. CPU chỉ đọc candidate sau D2H/event; ReID crop dùng chính ảnh gốc và ROI sau đổi tọa độ, không crop ảnh đã letterbox hoặc ảnh đã vẽ.
4. ReID inference chờ crop batch sẵn sàng; feature D2H hoàn tất trước association cần ngoại hình.
5. Tracker chỉ có một owner thay đổi state. Nếu tách predict để chồng lấp ReID, predict đúng một lần sau H tương ứng; association/update chỉ chạy sau kết quả cần thiết cùng frame. Phải tách API prepareFrame/associateAndUpdate, không gọi update cũ thêm một lần predict.
6. Frame k+1 không được commit trước k. CMC cũng chạy tuần tự trên cặp frame đã nhận xử lý; ticket out-of-order phải reorder hoặc reject theo generation.
7. Slot chỉ trở lại pool sau khi các GPU event và reader CPU hoàn tất. Context/buffer không bị dùng đồng thời sai trên cùng instance.
8. Đổi sequence: drain/cancel theo trạng thái rõ, chờ tài nguyên còn chạy, reset CMC/Tracker/Visualizer, tăng generation và bỏ kết quả sequence cũ.

### 6.2. Hai chế độ nguồn

- Offline benchmark: xử lý đủ frame theo thứ tự; queue backpressure, không drop; dt theo nguồn. Writer ghi frame ID gốc với convention KITTI/MOT rõ, ghi cả các frame không có track trong manifest/counts.
- Camera latency: queue giới hạn, có thể bỏ frame trước khi được nhận vào pipeline. CMC lấy từ frame xử lý trước đến frame xử lý mới; UKF dùng delta timestamp tương ứng. Nếu CMC chạy trên mọi frame capture thì phải compose transform đúng, không lấy H của một bước capture áp cho bước tracking dài hơn.
- Thời gian max_age/confirmation nên định nghĩa theo giây hoặc rõ theo processed frames, không tự giữ cùng 30 khi tần suất xử lý đổi. Báo captured/processed/dropped FPS, sensor-to-result latency và age of frame riêng.
- Có thể bỏ frame render để tránh chặn tracking; không bỏ tracker state commit chỉ vì render chậm. Queue output cũng có giới hạn.

## 7. CUDA cụ thể và quản lý bộ nhớ

### 7.1. Kernel ưu tiên triển khai

| Kernel | Input -> output | Yêu cầu kiểm chứng |
|---|---|---|
| yolo_preprocess.cu | ảnh gốc có pitch -> tensor NCHW + padding | round/pad/interpolation/RGB/range như CPU reference |
| yolo_decode_filter.cu | output theo manifest -> compact candidate list | class policy/tie như cấu hình; đếm overflow, không cắt thầm |
| reid_preprocess.cu | ảnh gốc + ROI descriptors -> Bx3x128x128 | clip hai góc, mapping batch, resize/RGB/ImageNet đúng |
| feature_normalize.cu (tùy chọn) | Bx256 -> normalized features + valid mask | giữ theo contract graph; không chuẩn hóa lặp vô ích |

Baseline CUDA giữ resize và normalize theo cùng các bước số học như reference trong dung sai; chỉ fuse thay đổi thời điểm làm tròn khi đã đánh giá. GPU bilinear lấy từ ảnh byte rồi chuẩn hóa trực tiếp có thể khác CPU resize ra byte trước; phải so tensor và feature, không chỉ nhìn ảnh.

Không cudaMalloc/cudaFree trong hot path; preallocate slot/device tensor/crop descriptors/output/workspace và reuse. Candidate capacity/batch limit có thể tăng có kiểm soát hoặc fail rõ; top-K là thay đổi chính sách phải đo chất lượng, không che overflow thành giới hạn phần cứng.

### 7.2. Bộ nhớ trên Nano

Đo pageable+device, pinned staging và multimedia/EGL interop khi cần. Tegra dùng chung DRAM nhưng các vùng nhớ có hành vi cache/coherency khác nhau. Với CC<7.2, pinned memory không được cache trên CPU và cudaHostRegister không được hỗ trợ theo tài liệu CUDA10.2; không pin toàn bộ ảnh rồi cho CPU CMC quét lặp. Dùng pool nhỏ, không tạo pinned buffer từng crop. Không coi Unified Memory/zero-copy là mặc định nhanh nhất.

Ở bước đơn giản, CPU giữ ảnh BGR để CMC, GPU giữ bản ảnh đã upload để dùng chung YOLO/ReID. Khi decode video chiếm nhiều thời gian, thử nvv4l2decoder/nvvidconv và surface interop; OpenCV appsink trả BGR CPU không tự là zero-copy. Đường NV12/RGBA phải có conversion/stride/lifetime đúng, và nhánh CPU CMC cần small-gray tương ứng.

Số slot khởi đầu nhỏ (ví dụ 2), đo trước khi tăng. Budget = engines+contexts/workspaces + frame slots + tensor YOLO + B crop tensors/features + CMC/CPU + hệ điều hành. Cộng RAM toàn hệ và cudaMemGetInfo; không cộng hai lần DRAM shared như hai ngân sách độc lập. Swap chỉ có thể hỗ trợ build; không dùng để coi inference đang paging là đạt realtime.

## 8. Chất lượng tracking: thay theo từng thí nghiệm

### 8.1. Sửa bắt buộc trước tuning

- TRACKER-01: mapping recovery bất biến, mỗi track/detection tối đa một cặp mỗi frame; assert invariant trong kiểm thử.
- YOLO-02/REID-02: shared helper clip hai góc và validate, không sinh hộp giả sát biên.
- MATCH-01/TRT-01..03: feature finite/valid, shape/dtype/buffer đúng, không dùng output cũ.
- TRACKER-02/TRACK-04: truyền n_init/max_age, định nghĩa constructor n_init=1 và ranh giới xóa.
- TRACKER-08: explicit valid mask và unmatched cost/mục tiêu; không cho sentinel hoặc cặp vượt gate tham gia như cặp thật.
- TRACKER-04/MATCH-02: bỏ recovery không ràng buộc, thiết kế xác thực motion/geometry/appearance và bảo vệ EMA.

### 8.2. UKF, Matching và CMC chung mô hình

- dt lấy từ FrameMeta; Q theo mô hình thời gian. UKF cung cấp projection dùng cho gating/update, cùng resolution/observation/noise contract; không duplicate một mô hình approximate riêng trong Matching mà không ghi rõ.
- Quyết định observation model cho truncated boxes; thay sentinel -1000 bằng mô hình có ý nghĩa và kiểm chứng, không xóa sigma tùy tiện. Tách occlusion/biên khỏi clamp trạng thái vô điều kiện.
- CMC map prev_processed->current; transform mean/covariance toàn trạng thái theo Jacobian phù hợp, giữ gamma đúng đơn vị, identity không drift. Quality yếu thì skip CMC với trạng thái và bất định được định nghĩa; không mặc định H identity là chắc chắn camera đứng yên.
- Noise diagonal Q/R/P khởi tạo tính trực tiếp có floor; reuse eig decomposition có cùng state; gain solve thay inverse. Đổi root sang Cholesky hoặc square-root UKF là thí nghiệm riêng vì sigma orientation có thể đổi moment phi tuyến.
- Chính sách clamp/soft reboot và update failure phải đồng nhất covariance/hits/feature/last_bbox; expose kết quả update, không luôn reset missed sau lỗi số.
- CMC tăng chất lượng nhờ phân bố điểm nền/quality gate; CPU baseline chồng lấp GPU. Detection mask frame hiện tại làm thay dependency, chỉ thử sau baseline; dùng prior-frame mask thì phải đổi hệ tọa độ đúng.

### 8.3. Các ứng viên tăng chất lượng sau baseline

1. Hai mức confidence kiểu ByteTrack: high score association trước, low score chỉ cứu track phù hợp, không tạo ID mới từ box yếu; giữ noise/EMA theo độ tin cậy. Nới detector threshold và association phải cùng cấu hình, đo tải NMS/ReID.
2. ReID mặc định cho mọi detection hợp lệ theo batch để bảo toàn baseline. Sau đó thử chỉ tính cho nhóm ambiguous/lost/new hoặc các lần refresh cần thiết. Easy match phải qua class/motion/geometry chặt; chưa commit trước khi quyết định có cần feature. Không gọi giảm tần suất ReID tương đương hành vi.
3. EMA theo confidence/chất lượng crop/thời gian, không cập nhật từ recovery yếu. Không hardcode bỏ mọi vật thể nhỏ sát biên theo cùng 60 px cho hai lớp.
4. Tuning noise/gates/lifecycle theo validation sequence, đánh giá riêng lớp và tình huống. Không thêm tất cả heuristic cùng lúc; ablation từng nhóm và interaction cuối.
5. Fine-tune/distill và audit PID/split là hướng nghiên cứu hoãn ngoài phạm vi hiện tại. Đợt C++ giữ nguyên model; trước hết cải thiện crop/association/EMA và kiểm chứng feature/ID trên dữ liệu đánh giá độc lập.

## 9. Tối ưu CPU bổ trợ

- Association theo indices, feature matrix liên tục, mask byte, bucket time_since_update, gating sớm theo class, cache raw metrics đúng state generation; batch-remove unmatched thay erase mỗi cặp.
- Hungarian dùng const input/view khi không transpose, workspace tái sử dụng, kiểm tra finite và bounds; tie policy được kiểm chứng. Không chuyển solver lên CUDA trước khi có bằng chứng tải đủ lớn.
- UKF Eigen fixed-size double giữ ổn định; không fast-math toàn target. Thử SIMD cosine với scalar reference; precision thay đổi có thể đổi cặp sát gate.
- Giới hạn OpenCV/Eigen/worker threads để tránh oversubscription trên CPU Nano, không mặc định bật OpenMP mọi vòng track. Đo CMC + decoder + writer đồng thời.
- Visualizer tùy chọn/headless, TTL/prune trajectories/reset; xuất snapshot immutable cho worker, không vẽ vào ảnh còn dùng bởi CMC/GPU upload/ReID.
- Result writer append/buffer vừa phải, không tích lũy cả sequence dài trong RAM; log tổng hợp theo khoảng thời gian, không flush mỗi frame.

## 10. Build và bố cục source dự kiến

```text
cpp/
  configs/nano_baseline.*          # cấu hình phiên bản hóa, parser có kiểm tra
  include/pipeline/{FramePacket,Pipeline}.hpp
  include/models/{TensorDesc,InferenceTicket}.hpp
  include/cuda/Preprocess.hpp      # interface C++14 POD
  src/cuda/{YoloPreprocess,ReidPreprocess,YoloDecode}.cu
  src/pipeline/{Pipeline,FramePool}.cpp
  src/io/{FrameSource,ResultWriter}.cpp
  src/utils/Profiler.cpp
  tests/                           # kiểm thử lỗi/mapping/numerics thực sự cần thiết
```

Đây là đường dẫn dự kiến, chưa tạo các file thực thi trên. Chỉ tạo target CUDA khi bật ENABLE_CUDA_PREPROCESS; runtime production yêu cầu TensorRT, fail configure nếu thiếu, Dummy chỉ có target phát triển rõ tên. Tách ENABLE_PROFILING và ENABLE_VISUALIZATION. CMake liệt kê .cu, link cudart/TensorRT đúng, giới hạn cờ Cortex-A57 cho target Nano và CUDA sm_53 cho .cu. CMake cũ không có cùng tính năng architecture với bản mới; dùng cách cấu hình hỗ trợ bởi toolchain đã pin, không copy option của CMake hiện đại vào 3.10.

Build script lấy thư mục theo vị trí script, build path/config rõ, số job theo RAM; không ép -j4 trên mọi máy và không tự tạo swap. requirements.txt là môi trường Python/OpenVINO desktop, không cài nguyên xi như runtime Nano. Không sửa import/entry point Python trong đợt này; không xóa source đang sửa dở.

## 11. Đánh giá và tiêu chí nghiệm thu

### 11.1. Bốn baseline có tên rõ

| Baseline | Mục đích |
|---|---|
| B0 snapshot hiện tại | lưu commit/dirty patch, config, model và known failures; không dùng run crash/decoder sai làm baseline hiệu năng thắng |
| B1 corrected CPU-preprocess C++ | sửa correctness, evaluator/reader/writer đúng, model/shape đã xác minh; baseline chính |
| B2 CUDA-equivalent | CUDA preprocess + batch/runtime/CPU optimization, giữ chính sách B1; so tensors/metrics/results |
| B3 accuracy candidates | confidence/association/CMC/UKF/EMA/model tuning từng biến; chọn bằng validation rồi chạy test khóa |

Tách train/validation/test theo sequence/identity phù hợp. Không tune trên toàn KITTI rồi dùng cùng sequence báo unseen. Lưu một manifest input/frame/timestamp/checksum chung cho mỗi run.

### 11.2. Các phép kiểm chứng bắt buộc

- Unit: bbox hai góc/NaN/biên, batch slot mapping và batch tail, all-invalid feature, recovery nhiều matches, assignment brute-force nhỏ, UKF covariance/sigma reconstruction, CMC identity/translation/rotation/scale, sequence reset và failure rollback.
- Numeric parity: cùng crop/frame, dùng tiền xử lý C++ CPU làm reference cho CUDA; so tensor, raw output, feature cosine và detection trên cùng engine hiện có. So ONNX/TensorRT FP32 bổ sung khi cần chẩn đoán sai số, không yêu cầu sửa Python. Chốt tolerance theo artifact/precision sau đo, không tự đặt tolerance rộng để che lỗi.
- Integration: fake slow/out-of-order tickets, slot reuse, input bị rơi, timestamp gap, no detections, frame source mới; không stale result/feature, không double-predict/update và mỗi cặp một-một.
- Accuracy: TrackEval Kitti2DBox theo version pin, Car/Pedestrian riêng; HOTA/DetA/AssA, IDF1, MOTA, IDSW, Frag, FP/FN, detector precision/recall và small/occluded/border subsets. Custom MOT báo tên giao thức riêng.
- Stress: video dài/đông vật thể, số candidate vượt capacity, peak memory, warm-up, thermal steady state và lỗi inference. Không gọi phát hiện lỗi engine là frame đúng không có người/xe.

### 11.3. Đo thời gian và tài nguyên

- Nsight Systems Embedded + NVTX khớp JetPack; CUDA events cho khoảng GPU trong stream, steady_clock cho CPU/end-to-end. Nsight capture ngắn đại diện, benchmark chính chạy không profiler.
- Từng stage: source/decode, upload, CMC, YOLO preprocess/infer/decode/NMS, ReID preprocess/infer/normalize/copy, predict/association/update, writer/render, queue wait.
- Báo mean/p50/p95/p99, throughput toàn hệ và latency frame; không cộng thời gian các nhánh overlap để suy ra end-to-end. Capture hardware FPS và xử lý offline nhanh hơn thời gian thực là hai phép đo riêng.
- Ghi số candidate/detection/track/batch/inlier, drop/error counts, queue depth, RAM, CPU/GPU clocks/utilization/nhiệt/power mode bằng telemetry Nano phù hợp. Khóa điều kiện nguồn điện/tản nhiệt; không tự tăng xung như một thay đổi code.
- Warm-up model trước measurement, nhưng không xóa frame đầu khỏi chấm accuracy; nếu warm-up bằng frame thật vẫn phải xử lý đầy đủ state và output. Repeated runs ít nhất 3 lượt steady-state, công bố độ biến thiên và sample count cho percentile.
- Tiêu chí vận hành: không tăng memory vô hạn, không dùng paging để đạt workload, inference lỗi bằng 0 ở run hợp lệ, output đúng số frame theo chế độ. Mọi cấu hình thắng phải đạt quality gate theo lớp, không chỉ FPS.

## 12. Thứ tự triển khai và đầu ra từng giai đoạn

| Giai đoạn | Việc chính | Phụ thuộc | Điều kiện chuyển tiếp |
|---|---|---|---|
| P0 | ghi manifest board/SDK/model đã cung cấp, profiling và output writer C++; xác minh metadata runtime | không | chạy baseline C++ trên hai engine hiện có, có trace/output tái lập; không chờ sửa Python |
| P1 | recovery mapping, bbox, valid features, runtime status/ownership, config lifecycle | P0 | kiểm thử correctness pass, tạo B1 có kết quả chấm thật |
| P2 | NVTX/events/telemetry, baseline module và end-to-end | P1 | biết bottleneck theo cảnh và RAM budget |
| P3a | runtime device I/O + CUDA YOLO preprocess, giữ decode/NMS CPU | P2 | parity tensor/detection và lợi ích đo được |
| P3b | CUDA ReID crop + micro-batch + slot mapping, raw frame reuse | P3a/runtime | parity feature, batch tail/lỗi đúng, B2 nhanh hơn hoặc rollback phần không lợi |
| P4 | CMC overlap, bounded I/O/output queues, CPU allocation/UKF/Hungarian optimization | P3b | deterministic ordering, stress/race tests, chất lượng không suy giảm |
| P5 | CUDA decode/NMS hoặc optical flow nếu còn bottleneck | P4 profile | lợi ích toàn hệ vượt overhead, contract/parity đúng |
| P6 | association high/low, recovery/EMA, UKF/CMC tuning; giữ model hiện có | B1/B2 + validation | đạt quality gate đồng thời FPS mục tiêu tương đối |
| P7 | freeze config/engine, hold-out test, thermal long run, release docs | cấu hình thắng | báo cáo tái lập và cấu hình fallback |

Tách P4 thành những thay đổi nhỏ có benchmark riêng; không bật toàn bộ CUDA/concurrency/heuristic trong một commit. P6 có thể nghiên cứu sau B1 trong nhánh riêng nhưng phải tích hợp/chấm lại trên pipeline CUDA cuối. Không giả định giai đoạn nào chắc tăng tốc nếu chưa có số đo; giữ đường reference để rollback.

Đầu ra triển khai cần có: source patches theo giai đoạn, tests, manifest engine/config, fixture parity, report CSV/JSON, trace profiling, kết quả TrackEval, hướng dẫn build/run trên board và danh sách giới hạn còn lại.

## 13. Đối chiếu ghi chú cũ

| Nhóm kế hoạch | Mã ghi chú liên quan |
|---|---|
| Correctness nền | TRACKER-01/02/04/08/09/10, MATCH-01/02/04, YOLO-01/02/03/06, REID-02/03/04/06, TRT-01/02/03/06 |
| CUDA/inference | REID-01/05, YOLO-04/05, TRT-04/05, MAIN-01/02, PROF-01 |
| CPU/association | TYPES-01, TRACKER-03/06/11/12, MATCH-03/05/06/07, HUNG-01..04 |
| Dynamics/appearance | UKF-01..07, TRACK-01..07, CMC-01..06, TRACKER-05/07/13, MAIN-04 |
| Toàn hệ bổ sung | SYS-01..05, EVAL-01..03, MODEL-01, VIS-01, BUILD-01; SYS-05 là hợp đồng đồng bộ mục 5/6 và phần bổ sung OPTIMIZATION_NOTES |

Các mục kiểu đổi namespace, dọn include, pow(h,2) xếp sau: không để sửa phong cách che các lỗi decode/measurement/association hay chi phí inference.

## 14. Nguồn kỹ thuật đã đối chiếu

- [NVIDIA JetPack 4.6.6 và stack kế thừa](https://developer.nvidia.com/jetpack-sdk-466).
- [NVIDIA Jetson FAQ: phạm vi JetPack theo dòng thiết bị](https://developer.nvidia.com/embedded/faq).
- [NVIDIA compute capability: Nano 5.3](https://developer.nvidia.com/cuda/gpus/legacy).
- [NVIDIA hỗ trợ Nano FP32/FP16 thay INT8](https://forums.developer.nvidia.com/t/can-jetson-nano-import-int8/178500).
- [CUDA10.2 NVCC: dialect và compiler options](https://docs.nvidia.com/cuda/archive/10.2/cuda-compiler-driver-nvcc/index.html).
- [CUDA10.2 cho Tegra: memory/cache/interop](https://docs.nvidia.com/cuda/archive/10.2/cuda-for-tegra-appnote/index.html).
- [L4T accelerated GStreamer cho Nano](https://docs.nvidia.com/jetson/l4t/Tegra%20Linux%20Driver%20Package%20Development%20Guide/accelerated_gstreamer.html).
- [TrackEval KITTI adapter](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/kitti_2d_box.py), [MOT adapter](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/mot_challenge_2d_box.py). Khi triển khai pin commit thay vì theo master.
- [ByteTrack: code/phương pháp tham chiếu high/low detection](https://github.com/FoundationVision/ByteTrack).

Các lựa chọn kiến trúc/batch/queue nêu trên là phương án rút ra từ code hiện tại và giới hạn phần cứng; chưa phải kết quả benchmark của dự án.
