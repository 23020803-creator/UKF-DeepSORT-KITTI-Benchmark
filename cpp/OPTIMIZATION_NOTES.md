# Ghi chú đọc code và tối ưu C++

Cập nhật: 2026-11-08. File này được bổ sung khi đọc các module tiếp theo.
Các mục dưới đây là backlog. Một phần đã triển khai mã; chưa đo lại trên Nano. Xem [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) để phân biệt sửa mã với nghiệm thu.

Phương án triển khai đồng bộ toàn hệ, CUDA/CPU, thứ tự phụ thuộc và nghiệm thu: [JETSON_OPTIMIZATION_PLAN.md](JETSON_OPTIMIZATION_PLAN.md). Bổ sung rà soát toàn dự án ngày 2026-11-08 ở cuối file này.

## Baseline và phạm vi đã xác nhận

- Nguồn: [PROJECT_CPP_MIGRATION_SUMMARY.md](../PROJECT_CPP_MIGRATION_SUMMARY.md) và thông tin người dùng cung cấp. Board Nano B01 4GB, JetPack 4.6.x, CUDA 10.2, TensorRT 8.2.1. Đây là kết quả báo cáo từ board, chưa được đo lại trong workspace Windows.
- Chỉ triển khai tối ưu C++/CUDA/build và engine liên quan; hoãn sửa Python, training và converter. Các mục Python bên dưới được giữ làm lịch sử tham chiếu, không chặn tối ưu C++.
- YOLO11n: input `images` FP32 `[1,3,640,640]` RGB/NCHW, output `output0` FP32 `[1,84,8400]`, 4 tọa độ và 80 class scores. Người dùng xác nhận decoder hiện khớp; YOLO-01 còn phần kiểm tra metadata/capacity tại runtime. Engine FP16 không có nghĩa các tensor I/O phải là FP16.
- ReID ONNX dynamic batch `[batch,3,128,128]` -> `[batch,256]`; engine hiện dùng batch 1, C++ cũng xử lý từng crop. REID-01 cần engine mới có profile batch rõ và wrapper hỗ trợ shape/buffer tương ứng; giữ engine cũ để so sánh.
- Baseline báo cáo: chạy hết 154 frame, FPS trung bình 7.90538; frame đầu 1813 ms, các frame mẫu sau khoảng 124–125 ms. Timer `main.cpp` loại phần đọc video, vẽ và log; chưa gọi đây là FPS end-to-end. Breakdown trong báo cáo cần đo lại cùng phạm vi trước khi dự báo lợi ích.
- Chưa có số HOTA/IDF1/MOTA của baseline được cung cấp. Mục tiêu tăng độ chính xác cần output C++ và công cụ chấm độc lập; không cần sửa pipeline Python để bắt đầu.

## Cách dùng

- P0: lỗi có thể làm sai kết quả hoặc truy cập bộ nhớ không hợp lệ.
- P1: cần xử lý để cấu hình đúng và đo hiệu năng đáng tin cậy.
- P2: cải thiện hiệu năng; cần đo trước và sau để xác nhận lợi ích.
- P3: cải thiện khả năng đọc và bảo trì.
- Trạng thái: Chưa làm / Đang làm / Đã làm / Hoãn.
- Giữ ID ổn định cho từng mục. Bổ sung bằng chứng, kết quả đo và commit khi hoàn thành.
- Dòng code có thể thay đổi; dùng tên hàm và đoạn mã làm mốc chính.

## Quy ước namespace

**NS-01 — Giữ `std::` rõ ràng — P3 — Chưa làm (giữ quy ước hiện tại)**

- Không cần thêm `using namespace std;` vào `main.cpp`.
- `using namespace std;` chỉ ảnh hưởng tra cứu tên lúc biên dịch, không làm chương trình chạy nhanh hơn và không tự giảm bộ nhớ.
- Việc đưa toàn bộ tên trong `std` vào phạm vi tra cứu có thể gây nhập nhằng với tên từ dự án hoặc thư viện khác khi dùng tên không có tiền tố.
- Trong header, tránh đặt `using namespace std;` ở phạm vi toàn cục vì mọi file include header đó đều bị ảnh hưởng.
- Nếu cần viết ngắn, dùng khai báo chọn lọc trong phạm vi hẹp, ví dụ `using std::cout;` bên trong một hàm.
- `using namespace ukf_deepsort;` hiện có trong `main.cpp` có thể giữ ở file nhỏ này. Có thể thay bằng `namespace uds = ukf_deepsort;` và `uds::Tracker` nếu cần làm rõ nguồn gốc tên; đây là chỉnh sửa bảo trì, không phải tăng FPS.

## Các mục từ main.cpp

### MAIN-01 — Đo thời gian riêng từng công đoạn — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: vòng `while (cap.read(frame))`, từ `t_start` đến `t_end`.
- Hiện chỉ có tổng thời gian CMC + YOLO + ReID + Tracker + lấy kết quả; chưa biết công đoạn nào chiếm nhiều thời gian nhất.
- Bổ sung thời gian đọc frame, CMC, YOLO, ReID, Tracker, lấy kết quả, vẽ, ghi log và toàn vòng lặp. Khi đo đọc frame, cần đặt mốc trước `cap.read()`.
- Ghi kèm số detection và số track; tổng hợp trung bình, p50, p95 thay vì chỉ xem FPS từng frame.
- Giữ riêng tốc độ xử lý thuật toán và tốc độ toàn vòng lặp để so sánh đúng phạm vi.
- Dùng `std::chrono::steady_clock` để đo khoảng thời gian.
- Kiểm chứng: chạy cùng video, engine, thiết bị, cấu hình nguồn điện và tùy chọn hiển thị; lưu kết quả làm baseline.

### MAIN-02 — Tách warm-up khỏi thống kê ổn định — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Hiện thống kê gồm cả các frame đầu; chi phí khởi động lần suy luận đầu có thể làm lệch số đo.
- Xác định số frame warm-up bằng quan sát thời gian trên thiết bị đích. Vẫn xử lý chúng bình thường nhưng tách thống kê.
- Nếu warm-up bằng dữ liệu giả trước video, cần tránh để dữ liệu đó làm thay đổi trạng thái CMC/Tracker của sequence thật.
- Kiểm chứng: báo riêng khởi động, xử lý frame đầu và hiệu năng sau warm-up.

### MAIN-03 — Kiểm tra engine trước khi chạy — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: sau khi tạo `detector` và `reid`.
- Main hiện chỉ kiểm tra `cap.isOpened()`; cả hai lớp model đã có `is_valid()` nhưng main chưa gọi.
- Dừng với thông báo rõ nếu engine không hợp lệ khi chạy inference thật. Nếu cho phép chế độ Dummy để phát triển, phải ghi rõ chế độ đó và không dùng kết quả làm benchmark inference.
- Kiểm chứng: thử đường dẫn engine không tồn tại; chương trình phải báo lỗi rõ thay vì tiếp tục như một lượt chạy hợp lệ.

### MAIN-04 — Cấu hình bước thời gian UKF theo nguồn dữ liệu — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `Tracker tracker(30, 3, 0.42, 0.7, 10.0);`.
- `10.0` được dùng để tính `dt = 1/fps` trong UKF; không phải giới hạn FPS thực thi.
- Với video đọc đủ frame theo thứ tự, chọn dt theo FPS/timestamp của nguồn, không theo FPS xử lý đo được. Kiểm tra giá trị FPS nguồn có hợp lệ và có phương án dự phòng.
- Với camera hoặc pipeline bỏ frame, cân nhắc truyền dt từ timestamp giữa các frame được xử lý; việc này cần sửa giao diện Tracker/UKF.
- Kiểm chứng: đánh giá dự đoán chuyển động và chất lượng tracking trên nguồn có FPS khác nhau.

### MAIN-05 — Giảm chi phí ghi log từng frame — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `std::cout ... << std::endl;` trong vòng lặp.
- `std::endl` flush luồng xuất mỗi lần; cân nhắc dùng `'\n'` cho log thông thường và flush khi cần.
- Thêm mức log hoặc ghi log mỗi N frame / theo khoảng thời gian. Không loại thông tin lỗi quan trọng.
- Kiểm chứng: đo toàn vòng lặp khi bật/tắt log. Bộ đếm hiện tại kết thúc trước log nên không phản ánh trực tiếp chi phí này.

### MAIN-06 — Chỉ vẽ khi cần đầu ra ảnh — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `visualizer.draw(frame, results, current_fps);`.
- Hiện vẫn vẽ mỗi frame, trong khi `imshow` bị comment và main chưa ghi video ra file.
- Thêm tùy chọn hiển thị/ghi video; bỏ bước vẽ khi cả hai đều tắt.
- Kiểm chứng: kết quả tracking giữ nguyên; so sánh thời gian toàn vòng lặp trước/sau. Phép đo hiện tại kết thúc trước bước vẽ.

### MAIN-07 — Gom tham số và làm rõ đường dẫn — P3 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: đường dẫn mặc định và các tham số constructor.
- Đường dẫn `weights/...` phụ thuộc working directory. README dùng tên YOLO khác mặc định `yolo11n_fp16.engine` trong main; cần thống nhất theo model thực tế.
- Dùng tham số có tên qua CLI hoặc cấu trúc cấu hình thay vì nhiều số trực tiếp trong constructor; in cấu hình đầu lượt chạy để dễ tái lập.
- Làm rõ `iou_threshold=0.7` là ngưỡng chi phí; trong matching hiện dùng `1 - best_metric`, không phải yêu cầu IoU >= 0.7.
- Kiểm chứng: chạy từ các working directory được hỗ trợ với đường dẫn rõ ràng; log cấu hình khớp giá trị thực dùng.

### MAIN-08 — Nhận dạng camera ID đầy đủ — P3 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `input_src.size() == 1 && std::isdigit(input_src[0])`.
- Hiện camera ID nhiều chữ số như `10` đi vào nhánh chuỗi.
- Ưu tiên CLI rõ ràng như `--camera 10` và `--video path`, hoặc parse số nguyên đầy đủ có kiểm tra lỗi.
- Include trực tiếp các header đang dùng: `<cctype>`, `<algorithm>`, `<vector>` thay vì dựa vào include gián tiếp. Nếu dùng `std::isdigit` với char tổng quát, ép sang `unsigned char` trước.
- Kiểm chứng: nguồn camera, file video và đối số không hợp lệ được phân loại đúng.

### MAIN-09 — Giữ phép tính thống kê an toàn — P3 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: phép tính `avg_fps` cuối hàm.
- Ngoài `frame_idx > 0`, kiểm tra `total_time_ms > 0` trước khi chia. Khi tách warm-up, dùng đúng số frame đã tính vào tổng thời gian.
- Kiểm chứng: video rỗng hoặc không có frame được đưa vào thống kê trả kết quả xác định, không chia cho 0.

## Phát hiện liên quan cần xử lý khi đọc module tiếp theo

### TRACKER-01 — Không thay đổi danh sách ánh xạ khi đang áp dụng recovery matches — P0 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `Tracker::update()`, vòng `matches_v3`.
- Code lấy `actual_trk_idx = unmatched_trks_idx[match.first]` rồi erase phần tử khỏi chính `unmatched_trks_idx` trong vòng lặp.
- Các chỉ số Hungarian tham chiếu danh sách trước khi erase; sau erase có thể trỏ nhầm track hoặc ra ngoài phạm vi.
- Áp dụng matches trên danh sách ánh xạ bất biến; loại các track đã ghép sau khi áp dụng xong toàn bộ matches.
- Kiểm chứng: tình huống có ít nhất hai recovery matches với các vị trí khác nhau; mỗi detection phải cập nhật đúng track, không truy cập ngoài phạm vi.

### TRACKER-02 — Truyền cấu hình vòng đời xuống Track — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `Tracker::update()` tạo `std::make_unique<Track>(...)`; `Track.hpp` có `n_init_{3}`, `max_age_{30}`.
- Tracker lưu `n_init_` và `max_age_` nhưng chưa truyền vào Track. Thay cấu hình trong main có thể không thay đổi xác nhận/xóa track như mong muốn.
- Thống nhất chủ sở hữu cấu hình; truyền xuống constructor hoặc quản lý vòng đời tập trung.
- Kiểm chứng: thử `n_init` và `max_age` khác mặc định, kiểm tra thời điểm xác nhận và xóa. Lưu ý điều kiện xóa hiện là `time_since_update > max_age`.

### REID-01 — Đo suy luận từng crop trước khi thiết kế batch — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `ReidExtractor::extract()` gọi `extract_crop()` theo từng detection; `TrtEngine::infer()` đồng bộ stream mỗi lần.
- Cập nhật triển khai: ONNX hỗ trợ dynamic batch, engine đang dùng batch 1 theo xác nhận của người dùng. Không thể bật batch nhiều ảnh chỉ bằng cách đổi vòng lặp; phải build engine riêng với min/opt/max profile và đặt shape thực trước enqueue.
- Đây là ứng viên gây tăng latency khi số detection lớn; chưa có số đo để kết luận là nút thắt chính.
- Đo tổng ReID theo số detection và tách preprocess, truyền dữ liệu, inference, đồng bộ. Nếu chi phí đáng kể, cân nhắc batch với engine/profile và buffer hỗ trợ batch đúng.
- Không đơn giản xóa `cudaStreamSynchronize()`: caller hiện đọc output ngay sau infer, nên phải bảo đảm dữ liệu đã sẵn sàng trước khi sử dụng hoặc tái dùng buffer.
- Khi thử batch: chia detection hợp lệ của cùng frame thành micro-batch và giữ ánh xạ batch slot -> detection gốc, đặc biệt khi bỏ crop lỗi. Xử lý batch cuối không đủ phần tử bằng shape hợp lệ hoặc padding được thiết kế đúng; không để output padding cập nhật detection thật.
- So batch nhỏ (ví dụ 1,2,4,8 nếu engine/profile hỗ trợ) theo phân bố số detection thực; không chờ tích lũy nhiều frame chỉ để lấp batch vì làm tăng latency và thay đổi thời điểm tracking. Đo peak RAM/GPU memory, preprocess/copy/inference và tổng thời gian/frame, không chỉ throughput crop.
- Kiểm chứng: so sánh thời gian và vector đặc trưng, đồng thời đánh giá ID switches/chất lượng tracking trên cùng dữ liệu.

### TRACKER-03 — Giảm sao chép Detection trong các vòng matching — P2 — Chưa làm

- Vị trí: `valid_dets`, `level_dets`, `iou_dets`, `rec_dets` trong `Tracker::update()`.
- Sao chép Detection kéo theo sao chép vector feature. Cân nhắc danh sách chỉ số/tham chiếu và tái sử dụng buffer nếu profiling cho thấy chi phí đáng kể.
- Kiểm chứng: giữ nguyên các cặp ghép, track ID và kết quả; so sánh cấp phát và thời gian ở cảnh nhiều đối tượng.

### TRACKER-04 — Recovery đang chấp nhận cả hộp không giao nhau — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: vòng 3 gọi `linear_assignment(..., 1.0, ...)`. Matching trả cost 1 khi không giao nhau và chấp nhận cost <= max_distance.
- Vì vậy một cặp cùng class nhưng không giao nhau vẫn có thể được chấp nhận trong recovery. Vòng này không có cosine/Mahalanobis gating như vòng 1.
- Xác định điều kiện recovery có chủ đích (ngưỡng hình học, ngoại hình hoặc chuyển động) trước khi điều chỉnh; so sánh ID switches, IDF1/HOTA và recall. Đây là thay đổi hành vi, không chỉ tối ưu tốc độ.

### TRACKER-05 — Điều kiện loại track ở biên chưa thực hiện ngưỡng 15 như comment gợi ý — P1 — Chưa làm

- Vị trí: đầu `Tracker::update()`, gọi `mark_missed()` khi ở biên và `time_since_update > 15`.
- Với track CONFIRMED, `mark_missed()` chỉ xóa khi `time_since_update > max_age_` của Track (mặc định 30). Lời gọi ở ngưỡng 15 không tự xóa sớm track đã xác nhận.
- Làm rõ chính sách giữ/xóa track ở biên, tránh sửa mà làm giảm khả năng phục hồi đối tượng bị che khuất. Kiểm chứng quanh ngưỡng và với vật thể quay lại ảnh.

### TRACKER-06 — Giảm quét và cấp phát trong cascade sau khi profiling — P2 — Chưa làm

- Vị trí: vòng level 1..max_age, tạo vector/matrix và erase-remove sau mỗi match.
- Cân nhắc nhóm track theo time_since_update một lần, tái sử dụng buffer, reserve theo kích thước thực tế và loại matched indices một lượt bằng mask. Tránh reserve quá lớn trên thiết bị hạn chế RAM.
- Dừng cascade khi không còn track hoặc detection chưa ghép. Giữ nguyên thứ tự ưu tiên và ánh xạ chỉ số.
- Các phép `unmatched_dets_idx = new_un_dets` hiện là copy assignment; cân nhắc swap/move hoặc buffer luân phiên, có kiểm tra vòng đời dữ liệu. `get_results()` có thể reserve theo số track; đây là tối ưu nhỏ cần đo.
- Nếu profiling chỉ ra cấp phát ma trận là đáng kể, cân nhắc buffer ma trận liên tục được tái sử dụng thay cho vector-of-vectors; cần phối hợp Matching/Hungarian và tính cả chi phí sao chép ma trận trong solver.
- Kiểm chứng: cùng cặp ghép và kết quả với bản gốc sau khi sửa lỗi P0; đo theo số track, detection và tuổi mất dấu.

### TRACKER-07 — Làm rõ chính sách lọc và phân nhóm track — P3 — Chưa làm

- Vị trí: lọc detection sát biên (15 px, rộng < 60 px); cascade vòng 1 không lọc CONFIRMED/TENTATIVE.
- Ngưỡng pixel cố định có thể ảnh hưởng khác nhau theo độ phân giải và class; kiểm tra recall vật thể nhỏ trước khi đổi sang cấu hình hoặc tỷ lệ ảnh.
- Code hiện cho cả track tentative và confirmed vào cascade ReID; ghi đúng hành vi này, không mặc định coi giống một triển khai DeepSORT khác. Nếu đổi chính sách phải đánh giá lại chất lượng.
- Việc lọc detection đang diễn ra sau ReID trong main. Nếu muốn lọc trước để tiết kiệm inference, phải giữ nguyên tiêu chí và xem xét ảnh hưởng các thành phần cần detection.

### TRACKER-08 — Đưa ngưỡng hợp lệ vào bài toán assignment — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: vòng 2 `Tracker::update()` gọi `linear_assignment(iou_cost, ..., iou_threshold_, ...)`; wrapper trong Matching.cpp chạy Hungarian trước rồi mới loại cặp vượt max_distance.
- Vòng 1 đã gán cost cấm cho cặp vượt cosine_threshold; vòng 2 chưa làm tương tự cho ngưỡng hình học. Một cặp vượt ngưỡng có thể tham gia phương án tối ưu rồi bị bỏ, khiến bỏ lỡ một phương án khác có nhiều cặp hợp lệ.
- Ví dụ ngưỡng 0.7, ma trận [[0.0, 0.6], [0.6, 0.8]]: Hungarian chọn đường chéo tổng 0.8, sau lọc còn 1 cặp; ghép chéo tổng 1.2 có 2 cặp đều hợp lệ.
- Xác định mục tiêu: ưu tiên số cặp hợp lệ hay chấp nhận unmatched với chi phí cụ thể. Mã hóa mask hợp lệ trước solver, đồng thời hỗ trợ unmatched/dummy với chi phí phù hợp; không chỉ hạ/cắt mọi cost vượt ngưỡng về cùng ngưỡng vì có thể vẫn nhận cặp sai. Vẫn kiểm tra lại sau solver.
- Đây là vấn đề tích hợp Tracker/Matching; không kết luận bản thân thuật toán Hungarian sai.
- Kiểm chứng: ma trận ví dụ, ma trận chữ nhật, tất cả cặp bị cấm, nhiều phương án đồng chi phí; sau đó đánh giá ID switches và recall trên sequence thật.

### TRACKER-09 — Đồng nhất phép chiếu Mahalanobis với UKF và kích thước ảnh — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: vòng 1 gọi `compute_mahalanobis_distance()` không truyền img_w/img_h. Matching.cpp clip theo 1242x375; `TrackUKF::measurement_function()` cũng dùng kích thước cố định đó.
- Nếu đầu vào khác kích thước, gating và cập nhật đo lường có thể dùng vùng ảnh không đúng. Truyền cấu hình kích thước thống nhất qua Tracker/Matching/UKF; sửa riêng Tracker không đủ.
- Matching hiện clip mean thành mean_proj nhưng dùng block covariance 4x4 thô + R. Khi phép đo có clip phi tuyến, đây là xấp xỉ, chưa phải covariance phép chiếu sigma points của UKF. Cân nhắc API UKF trả predicted measurement và innovation covariance nhất quán, cache cho các cặp dùng cùng trạng thái dự đoán.
- Sau lần thử LLT thứ hai, code chưa kiểm tra thành công trước solve; chưa loại giá trị Mahalanobis không hữu hạn/âm bất thường. `NaN > gate` là false nên không thể chỉ dựa vào phép so sánh vượt ngưỡng để loại số lỗi.
- Kiểm chứng: ảnh khác độ phân giải, hộp cắt biên, track ngoài ảnh, covariance suy biến; không cho kết quả solve lỗi đi vào assignment. Đánh giá lại ngưỡng gating sau khi sửa mô hình phép chiếu.

### TRACKER-10 — Chính sách cho feature thiếu/lỗi và detection không hợp lệ — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: đầu update, hai vòng cosine và các lời gọi Track::update(). Liên quan TYPES-01/TYPES-02 nhưng cần thêm hành vi xử lý trong Tracker.
- Hiện feature rỗng hoặc toàn 0 cho cosine cost 1, nên bị loại ở cả vòng 1 và 2 dù hình học có thể rất tốt; chỉ còn recovery rộng ở vòng 3. Matching còn dùng min kích thước feature thay vì yêu cầu số chiều khớp.
- Kiểm tra số chiều dự kiến, giá trị hữu hạn và norm; đánh dấu feature không hợp lệ. Khi thiếu ngoại hình, cân nhắc fallback hình học + gating chuyển động chặt cho track phù hợp, không bỏ kiểm tra ngoại hình cho mọi cặp.
- Không cập nhật EMA bằng feature lỗi. Xác thực bbox hữu hạn, w/h dương và confidence hợp lệ trước matching/khởi tạo Track; giữ khả năng trạng thái dự đoán ở ngoài ảnh theo chính sách riêng.
- Kiểm chứng: feature rỗng, toàn 0, sai chiều, NaN/Inf, bbox lỗi; track không bị đổi ID hoặc nhiễm trạng thái do dữ liệu lỗi. Có đếm lỗi và ghi nhận fallback để tránh che giấu engine hỏng.

### TRACKER-11 — Loại cặp sớm và thu nhỏ assignment — P2 — Chưa làm

- Vị trí: vòng 1 tính toàn bộ cosine + Mahalanobis rồi mới lọc class/ngưỡng; vòng 2 tính cả hai ma trận trước gating.
- Xét class trước các phép feature/solve đắt; chọn thứ tự geometry/motion/appearance dựa trên profiling và giữ nguyên tiêu chí của từng vòng. `continue` sau khi đã tạo ma trận không tiết kiệm các phép đã tính.
- Loại hàng/cột không có ứng viên hợp lệ trước Hungarian và ánh xạ ngược đúng; có thể tách bài toán theo class vì các cặp khác class vốn bị cấm, nhưng phải bảo toàn mục tiêu unmatched (TRACKER-08) và quy tắc xử lý tie để so sánh.
- Không tự thay gating hiện có bằng top-K hoặc ngưỡng không gian mới rồi gọi đó là tối ưu tương đương: các cách này thay tập ứng viên và cần đánh giá chất lượng riêng.
- Kiểm chứng: số cặp trước/sau gating, số lần solve/độ lớn assignment, latency p95; kết quả phải giữ nguyên nếu chỉ sắp xếp lại phép tính tương đương và không có tie khác cách xử lý.

### TRACKER-12 — Tái sử dụng chi phí giữa các vòng, đúng trạng thái — P2 — Chưa làm

- Vị trí: cosine tính lại ở vòng 2 cho các cặp đã xét ở vòng 1; hình học tính lại ở recovery cho một phần cặp vòng 2.
- Track và detection còn unmatched chưa được Track::update trong các vòng trước; có thể cache theo chỉ số gốc của cặp và trạng thái dự đoán trong cùng frame.
- Cache lazy theo nhu cầu; so sánh với tiền tính toàn ma trận vì tính trước mọi cặp có thể tốn hơn cascade vốn dừng sớm. Bổ sung cache bbox dự đoán và measurement detection khi có lợi.
- Không tái dùng nguyên ma trận đã gán 1e5 bằng gating vòng trước: vòng sau có tiêu chí khác. Cache metric thô + trạng thái đã tính, rồi áp mask của từng vòng. Không dùng cache cho track đã update hoặc sang frame mới nếu chưa vô hiệu hóa.
- Kiểm chứng: so từng raw metric và cặp ghép với bản không cache, số phép tính thực tế, bộ nhớ và thời gian trên Nano; chỉ giữ nếu có lợi đo được.

### TRACKER-13 — Thử nghiệm confidence và chống nhiễm ngoại hình khi recovery — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: `det.conf > 0.5f` chỉ được dùng để khởi tạo; cả ba vòng ghép đều gọi cùng Track::update với feature.
- Track::update cập nhật EMA khi bbox ở trong vùng an toàn; nó không biết cặp đến từ recovery hoặc mức tin cậy của phép ghép. Recovery nhầm có thể vừa sửa trạng thái chuyển động vừa làm nhiễm ngoại hình, kéo dài lỗi ID.
- Cân nhắc truyền cờ chất lượng ghép/cho phép cập nhật feature; chỉ cập nhật ngoại hình cho cặp đủ tin cậy, vẫn định nghĩa rõ khi nào được cập nhật chuyển động và hits. Tránh khóa feature quá lâu với ngoại hình thực sự thay đổi.
- Nếu muốn dùng detection confidence thấp để cứu track cũ, phải phối hợp ngưỡng YOLO trong main (hiện 0.55); Tracker không nhận lại những detection đã bị detector loại. Tách ngưỡng tạo track và ngưỡng giữ track chỉ là thí nghiệm chất lượng, không mặc định tăng FPS.
- Kiểm chứng: bật/tắt từng chính sách trên tập validation tách biệt, đo IDF1/HOTA, ID switches, FP/FN, số track và chi phí ReID. Detection nhiều hơn có thể làm chậm; không tự hạ ngưỡng hoặc bỏ ReID theo chu kỳ khi chưa đánh giá.

## Kết quả rà soát Tracker.cpp ngày 2026-11-04

- Đã đối chiếu Tracker.cpp với Matching.cpp, Track.cpp, Track.hpp, phép đo UKF và solver Hungarian hiện tại.
- TRACKER-01..07 đã có; giữ ID, bổ sung chi tiết về buffer/copy tại TRACKER-06. Thêm TRACKER-08..13 cho những vấn đề chưa được mô tả đầy đủ.
- Thứ tự: sửa TRACKER-01; xử lý cấu hình/gating/dữ liệu ở TRACKER-02,04,05,08,09,10; thiết lập baseline PROF-01; đo rồi thực hiện TRACKER-03,06,11,12; thử nghiệm chính sách TRACKER-07,13 trên validation.
- Chỉ cập nhật ghi chú trong lượt rà soát này. Chưa sửa Tracker.cpp, chưa chạy benchmark Nano, chưa có số liệu chứng minh mức tăng FPS/độ chính xác. Các thay đổi cấu trúc giữ hành vi nên so sánh với baseline sau sửa lỗi; các thay đổi chính sách phải đánh giá riêng.

## Phương án profiling đã thống nhất

### PROF-01 — Nsight Systems + NVTX cho toàn pipeline — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Dùng Nsight Systems làm công cụ chính để quan sát CPU, CUDA, truyền dữ liệu và đồng bộ; thêm NVTX ranges cho Frame, CMC, YOLO, ReID, Tracker, Visualization và các bước con khi cần.
- NVTX là nhãn vùng xử lý; thời gian một range trên CPU không tự đồng nghĩa thời gian GPU thực thi. Phải đối chiếu timeline CUDA và luồng dữ liệu.
- Ưu tiên xác định chi phí ReID từng detection và các lần đồng bộ trước khi quyết định batch.
- Trên Jetson Nano, xác minh JetPack/L4T và chọn bản Nsight Systems Embedded tương thích; không mặc định dùng bản desktop mới nhất. Chưa xác minh phiên bản phần mềm trên thiết bị thực tế.
- Giữ `steady_clock` để ghi latency vận hành; không thêm đồng bộ GPU vào mọi vùng chỉ để đo vì có thể làm thay đổi hành vi pipeline.
- Đo sau warm-up với cùng video, engine, cấu hình nguồn điện/xung nhịp và chế độ hiển thị; ghi điều kiện nhiệt và số detection. Báo mean, p50, p95, FPS cùng phạm vi đo.
- Sau khi tối ưu, chạy đo hiệu năng riêng khi tắt profiler để hạn chế ảnh hưởng thu thập trace; đánh giá lại chất lượng tracking.
- Nguồn: https://developer.nvidia.com/embedded/develop/tools ; https://nvidia.github.io/NVTX/ ; https://docs.nvidia.com/nsight-systems/UserGuide/ ; https://forums.developer.nvidia.com/t/jetson-nano-nsight-systems-target-not-supported/256990

### PROF-02 — Google Benchmark cho hàm riêng lẻ — P2 — Chưa làm

- Dùng khi cần so sánh những phiên bản Matching, xử lý feature hoặc phép toán UKF với đầu vào cố định và trạng thái được chuẩn bị đúng cho mỗi lần đo.
- Không dùng một benchmark hàm riêng để kết luận FPS toàn hệ. Với GPU bất đồng bộ, phải xác định cách đo phù hợp; thư viện hỗ trợ `UseManualTime` khi cần bộ đo riêng.
- Nguồn: https://github.com/google/benchmark/blob/main/docs/user_guide.md

## Các mục từ include/utils/Types.hpp

### TYPES-01 — Quản lý feature và chi phí sao chép — P2 — Chưa làm

- `Detection::feature` dùng `std::vector<float>`; sao chép Detection có feature kéo theo sao chép dữ liệu và thường phát sinh cấp phát.
- Constructor nhận `const std::vector<float>& feat` nhưng `feature(feat)` vẫn sao chép để sở hữu dữ liệu; const reference chỉ tránh bản sao ở bước truyền tham số.
- Ưu tiên giảm sao chép Detection trong Tracker (TRACKER-03), đo cấp phát và tái sử dụng bộ nhớ trước khi đổi kiểu dữ liệu.
- Nếu feature luôn cố định 256 chiều, cân nhắc `std::array<float, 256>` kèm trạng thái feature hợp lệ, hoặc buffer liên tục phù hợp batch. Array bỏ cấp phát riêng cho mỗi feature nhưng sao chép Detection vẫn sao chép 256 số và làm mỗi Detection lớn hơn; không bảo đảm nhanh hơn.
- Không thay vector bằng array mà giữ nguyên các kiểm tra `empty()`; phải xác định rõ feature chưa trích xuất, suy luận thất bại và feature hợp lệ.
- Kiểm chứng: vector có đúng số chiều, hữu hạn, được chuẩn hóa theo hợp đồng; so sánh bộ nhớ, thời gian và kết quả matching trước/sau.

### TYPES-02 — Quy định hợp đồng bounding box và confidence — P3 — Chưa làm

- BBox lưu TLWH; constructor chưa kiểm tra chiều rộng/cao âm hoặc giá trị không hữu hạn. `area()` trả 0 với kích thước không dương nhưng không bảo đảm mọi trường hợp downstream an toàn.
- Xác định nơi kiểm tra dữ liệu ở ranh giới detector/tracker; quy định rõ khi nào clip vào ảnh. Không tự động clip mọi trạng thái UKF vì track dự đoán có thể đi ra ngoài ảnh.
- `aspect_ratio()` trả 1 khi h <= 1e-4; đây là giá trị dự phòng, không chứng minh bbox hợp lệ.
- `TrackResult::conf` mặc định 1.0; Tracker hiện cũng xuất 1.0. Nếu cần confidence thực, định nghĩa rõ nguồn và cách cập nhật thay vì hiểu nhầm đây là confidence YOLO.
- Kiểm chứng: bbox rỗng, âm, sát biên, ngoài ảnh; confidence đầu ra đúng ý nghĩa đã công bố.

### TYPES-03 — Làm gọn header và hiểu đúng inline — P3 — Chưa làm

- Types.hpp hiện chỉ dùng trực tiếp `<vector>`; `<string>` và `<algorithm>` không được dùng trong file. Trước khi bỏ, bổ sung include trực tiếp tại những file đang vô tình phụ thuộc vào chúng.
- Hàm được định nghĩa trong thân struct đã ngầm inline theo quy tắc C++; từ khóa inline hiện có không bắt buộc compiler chèn thân hàm tại nơi gọi và không tự bảo đảm tăng FPS.
- Kiểm chứng: build các translation unit sau khi chỉnh include. Đây chủ yếu là bảo trì và phụ thuộc biên dịch.

## Các mục từ Track.hpp và Track.cpp

### TRACK-01 — Soft reboot covariance cần giữ tính hợp lệ — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: Track::update(), nhánh chiều rộng thay đổi mạnh hoặc time_since_update > 1.
- Code ghi đè 4 phần tử đường chéo của covariance, giữ nguyên các tương quan chéo và các phần khác. Tính đối xứng được giữ nếu ma trận ban đầu đối xứng, nhưng tính xác định dương không được bảo đảm cho mọi trạng thái, nhất là khi một phương sai bị giảm.
- Đối chiếu UKF::update: khi sinh sigma points, eigenvalues được chặn dưới nhưng covariance P_ gốc chưa được thay bằng ma trận tái tạo từ eigenvalues đã chặn trước phép cập nhật P_ = P_ - K*Pzz*K^T. Nếu soft reboot làm P_ không hợp lệ, căn covariance dùng cho sigma và covariance gốc có thể không nhất quán; kiểm tra cả luồng UKF thay vì coi việc chặn eigenvalues đã giải quyết hoàn toàn.
- Xác định reset/inflation có cơ sở, kiểm tra SPD và độ hữu hạn, đo tần suất kích hoạt. Không tùy tiện xóa toàn bộ tương quan hoặc tăng noise quá lớn vì có thể làm gating mất chọn lọc.
- time_since_update > 1 nghĩa là đã có ít nhất một bước không cập nhật trước lần ghép lại, không phải chứng minh một lần mất dấu dài.
- Kiểm chứng: bbox dao động độ rộng, tái xuất hiện sau che khuất, covariance có tương quan lớn; kiểm tra LLT, innovation và chất lượng ID. Tách chi phí sửa SPD trong UKF khi profiling.

### TRACK-02 — Ràng buộc vận tốc cần nhất quán với dt và covariance — P1 — Chưa làm

- Vị trí: Track::update(), max_acc_x/y và nhánh đặt vy=0 khi đổi dấu.
- Code giới hạn delta vận tốc bằng 0.15*w/h mỗi lần update, chưa dùng dt. Đây là ngưỡng heuristic theo kích thước ảnh, chưa phải giới hạn gia tốc vật lý có đơn vị nhất quán khi đổi FPS.
- Sau khi UKF update, code sửa mean vận tốc nhưng không điều chỉnh covariance; đây là can thiệp hậu xử lý cần kiểm chứng về độ nhất quán. Nhánh vy có thể cản chuyển động đổi hướng thật hoặc đặt vy=0 vượt giới hạn delta vừa áp trước đó.
- Thử nghiệm ràng buộc phụ thuộc thời gian và độ bất định; ưu tiên mô hình/noise phù hợp trước khi bổ sung nhiều clamp. Không khẳng định phải bỏ clamp nếu chưa đánh giá.
- Kiểm chứng: cùng chuyển động ở nhiều FPS, xe đổi hướng/đảo chiều chuyển động ảnh, camera chuyển động; đo sai số dự đoán và ID switches.

### TRACK-03 — Giảm copy và chuẩn hóa feature lặp khi có hợp đồng rõ — P2 — Chưa làm

- Vị trí: constructor và Track::update(), sao chép norm_feat rồi chuẩn hóa; ReID hiện đã chuẩn hóa L2 đầu ra.
- Cân nhắc hợp đồng feature hợp lệ/đã chuẩn hóa ở biên module (TRACKER-10), tránh chuẩn hóa lại input và vector tạm mỗi lần nếu caller bảo đảm. Vẫn cần chuẩn hóa EMA sau khi trộn vì tổ hợp hai vector đơn vị thường không có norm bằng 1.
- Có thể trộn trực tiếp từ feature hợp lệ vào smooth_feature, kiểm tra chiều bằng nhau thay vì vòng lặp min chiều. Không để vector 0, NaN/Inf trở thành ngoại hình hợp lệ.
- alpha=0.9 ưu tiên ngoại hình cũ; margin 15 px chặn cập nhật ở biên nhưng constructor không áp cùng chính sách. Định nghĩa rõ chính sách khởi tạo/cập nhật ngoại hình ở biên và kiểm chứng trên đối tượng đi vào ảnh.
- Nếu smooth_feature đã hợp lệ, input toàn 0 và alpha dương, một lần EMA rồi normalize có thể giữ nguyên hướng ngoại hình cũ; không khẳng định mọi input toàn 0 đều làm nhiễm feature. Tuy nhiên constructor có thể lưu vector 0 như thể có feature, và input NaN/sai chiều vẫn cần chặn trước khi trộn (TRACKER-10).
- Kiểm chứng: so cosine và kết quả matching trong dung sai số, số cấp phát và thời gian Track::update; đánh giá thay đổi alpha/margin tách biệt với tối ưu giữ nguyên hành vi.

### TRACK-04 — Biên vòng đời và giao diện trạng thái — P3 — Chưa làm

- Liên quan TRACKER-02: hits bắt đầu 1, state bắt đầu TENTATIVE và chỉ xác nhận trong update. Nếu hỗ trợ n_init=1, constructor hiện chưa xác nhận ngay; cần định nghĩa và kiểm tra trường hợp này khi nối cấu hình.
- mark_missed xóa confirmed khi time_since_update > max_age, không phải >=; quy định rõ số frame giữ lại. Kiểm tra xác nhận, missed đầu tiên và ngưỡng tuổi với dữ liệu giả nhỏ.
- ukf() có overload trả tham chiếu có thể sửa, cho phép caller thay mean/covariance trực tiếp; cân nhắc API chuyên biệt để giữ invariant khi tái cấu trúc. Đây là bảo trì, không tự tăng FPS.
- Rà soát ngày 2026-11-07: `rg` trong cpp chỉ thấy khai báo getter last_bbox(), chưa thấy caller; có thể cân nhắc bỏ dữ liệu lưu trùng nếu không cần cho chức năng dự kiến hoặc caller ngoài cpp. Lợi ích nhỏ, không ưu tiên trước UKF/ReID. <memory> trong Track.hpp và <numeric> trong Track.cpp không dùng trực tiếp; dọn include chỉ mang lợi ích bảo trì.

### TRACK-05 — Chỉ ghi nhận observation sau khi cập nhật trạng thái thành công — P1 — Chưa làm

- Vị trí: Track::update() gán last_bbox trước UKF update, sau đó luôn tăng hits và đặt time_since_update=0. TrackUKF::update() hiện trả void, không có kết quả thành công/thất bại cho caller.
- UKF::update() dùng eigen solver và inverse; đường sinh sigma chưa kiểm tra es.info(). Track cũng chưa kiểm tra state/covariance hữu hạn sau update và clamp. Đây là thiếu cơ chế phát hiện/khôi phục khi lỗi số xảy ra, không phải bằng chứng mọi lượt update đều lỗi.
- Phối hợp UKF cung cấp status và chỉ commit trạng thái đo, bộ đếm, last_bbox, EMA khi cập nhật hợp lệ. Nếu cập nhật thất bại, giữ trạng thái dự đoán hợp lệ hoặc áp chính sách reinitialize/reject có chủ đích; xử lý Tracker để không tạo hai track hoặc tính matched/missed sai.
- Kiểm tra measurement hợp lệ tại ranh giới module theo TRACKER-10/TYPES-02; đừng để h dự phòng trong tlwh_to_xyah che giấu bbox lỗi. Kiểm tra đầu ra to_tlwh có kích thước hợp lệ theo chính sách mà không clip tùy tiện mọi trạng thái dự đoán.
- Kiểm chứng: bbox NaN/Inf, covariance lỗi, update bị từ chối; hits không tăng sai, feature cũ không bị hỏng, không xuất bbox không hữu hạn. Đo chi phí kiểm tra; tránh sao chép toàn Track mỗi frame nếu không cần.

### TRACK-06 — Thử nghiệm EMA thích nghi theo thời gian và chất lượng crop — P2 — Chưa làm

- Vị trí: alpha=0.9 cố định và margin=15 pixel trong Track::update(). Liên quan TRACK-03 và TRACKER-13; đây là thí nghiệm chất lượng, không phải tối ưu tương đương.
- Alpha cố định theo số lần cập nhật tạo tốc độ thích nghi khác nhau theo FPS, thời gian mất dấu và số lần crop bị chặn. Cân nhắc trọng số theo thời gian giữa các lần cập nhật feature hợp lệ, kết hợp chất lượng crop và độ tin cậy ghép.
- Không tăng trọng số feature mới chỉ vì lâu chưa cập nhật nếu crop/association không đáng tin. Cần timestamp/dt nguồn đúng; không dùng tốc độ chạy benchmark làm thời gian chuyển động.
- Chặn cập nhật EMA ở biên không đồng nghĩa có thể bỏ suy luận ReID cho detection ở biên: feature hiện tại vẫn có thể cần cho matching. Muốn giảm tần suất ReID phải phối hợp pipeline và đánh giá riêng.
- Kiểm chứng: đổi góc nhìn, che khuất, đi vào ảnh, nhiều FPS; đo IDF1/HOTA và ID switches, tách riêng tác động alpha, margin và chính sách confidence.

### TRACK-07 — Gom biểu thức covariance đơn giản sau các tối ưu chính — P3 — Chưa làm

- Vị trí: soft reboot tính std::pow(2*h,2) hai lần và std::pow(h,2).
- Có thể tính h2=h*h một lần rồi dùng 4*h2 cho cx/cy và h2 cho h, sau khi bảo đảm h hữu hạn/hợp lệ. Không thêm cache trạng thái phức tạp chỉ để tránh vài phép nhân.
- Compiler Release có thể đã tối ưu pow với số mũ 2; không khẳng định thay đổi này tạo tăng FPS đáng kể. Kiểm tra sai khác số và profiling trước khi ghi nhận lợi ích.

## Kết quả đối chiếu Track ngày 2026-11-07

- TRACK-01..04 đã có; bổ sung bằng chứng UKF, lưu ý vector 0 và nơi dùng last_bbox. Thêm TRACK-05..07 cho xử lý thất bại update, EMA theo thời gian/chất lượng và tối ưu biểu thức nhỏ.
- Liên kết thay vì tạo mục trùng cho dữ liệu lỗi (TRACKER-10), recovery làm nhiễm ngoại hình (TRACKER-13), cấu hình vòng đời (TRACKER-02), dt (MAIN-04) và đo hiệu năng (PROF-01).
- Ưu tiên: tính hợp lệ state/covariance và cấu hình đúng; giảm vector tạm/chuẩn hóa input lặp; sau đó mới thử chính sách EMA/clamp. Chỉ cập nhật tài liệu, chưa sửa mã thực thi hoặc đo trên Nano; mức cải thiện chưa được xác nhận.

## Các mục từ Matching.hpp và Matching.cpp

### MATCH-01 — Không dùng clamp để xử lý cosine không hữu hạn — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: compute_cosine_distance(), `std::max(0.0, std::min(dist, 2.0))`.
- Nếu dist là NaN, các phép so sánh trong min/max không xác thực dữ liệu; với thứ tự đối số hiện tại, NaN có thể trở thành cost 0, tức giống ngoại hình tối đa. Chặn feature lỗi trước dot và kiểm tra dot/dist hữu hạn trước clamp; giữ mask không hợp lệ rõ ràng.
- Liên quan TRACKER-10 và TRACK-03: yêu cầu đúng số chiều và norm hợp lệ; dùng min chiều không phải xử lý hợp lệ cho vector sai chiều. Clip [0,2] chỉ xử lý sai số số học nhỏ của cosine đầu vào hợp lệ.
- Kiểm chứng: feature chứa NaN/Inf, norm 0, lệch chiều; cặp lỗi không bao giờ được coi là cost 0 hay ghép ngoại hình thành công.

### MATCH-02 — IoM đối xứng có thể thưởng quá mức cho hộp lồng nhau — P1 — Chưa làm

- Vị trí: compute_iou_matrix(), IoM = intersection/min(area1,area2), chọn IoM khi > 0.8.
- Công thức hiện đối xứng theo hai hộp dù comment gọi Asymmetrical IoM. Hộp nhỏ nằm trong hộp lớn có thể có IoM gần 1 dù tỷ lệ diện tích rất khác và IoU nhỏ, dẫn tới cost rất thấp.
- Ví dụ diện tích 100 và 10000, giao 100: IoU xấp xỉ 0.01 nhưng IoM gần 1, cost gần 0. Không kết luận mọi cặp lồng nhau đều sai vì có trường hợp che khuất thật.
- Định nghĩa recovery cho occlusion cụ thể: thử ràng buộc tỷ lệ kích thước, motion/appearance hoặc độ bao phủ theo chiều có chủ đích; đánh giá false matches và recall. Ngưỡng iom=0.8 tạo chuyển đổi rời rạc từ IoU sang IoM, cần kiểm tra quanh ngưỡng.
- Xác định chính sách hộp clip ở biên: img_w/img_h hiện không được dùng trong hàm; không tự clip tất cả hộp mà chưa thống nhất với mô hình đo. Kiểm tra bbox hữu hạn/diện tích hợp lệ trước tính tỷ số.

### MATCH-03 — Thay set bằng mask cho chỉ số detection liên tục — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: linear_assignment(), std::set<int> assigned_dets.
- Detection có chỉ số 0..n-1; mask byte kích thước n có thể thay insert/find trong cây, giảm cấp phát node và truy cập rời rạc. Tái sử dụng buffer nếu profiling cho thấy có lợi.
- Kiểm chứng: matches/unmatched giống nhau ở ma trận vuông, chữ nhật và rỗng; đo khi nhiều track/detection. Không kỳ vọng cải thiện FPS toàn hệ nếu phần assignment nhỏ.

### MATCH-04 — Xác thực hợp đồng ma trận và kết quả solver — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: linear_assignment() trước Solve và trước truy cập assignment[r]/cost_matrix[r][c].
- Hiện giả định ma trận có đúng tracks.size() hàng và detections.size() cột, các hàng đồng kích thước, cost hữu hạn, assignment đủ hàng và c không vượt số cột. Nội bộ hiện tạo kích thước phù hợp nhưng API chưa bảo vệ trước dữ liệu/caller lỗi khi tái cấu trúc.
- Quy định rõ empty input hợp lệ và ma trận rỗng bất thường khi hai phía không rỗng. Kiểm tra cấu trúc khi vào API và finite tại nơi tạo cost; không âm thầm clamp dữ liệu hỏng thành cost tốt.
- Mask cấm ghép cần độc lập hoặc luôn kiểm tra lại class/validity; sentinel 1e5 không phải vô cực toán học, không cho max_distance cấu hình sai vô tình nhận sentinel.
- Liên quan TRACKER-08: hợp lệ hóa ngưỡng trước solver, mô hình unmatched rõ và kiểm tra cuối. Không tùy tiện truyền infinity/NaN vào solver Hungarian hiện tại.
- Kiểm chứng: sai số hàng/cột, ma trận rỗng, assignment lỗi qua stub khi cần, toàn cặp cấm; trả lỗi/xử lý xác định thay vì truy cập ngoài phạm vi.

### MATCH-05 — Tối ưu Mahalanobis sau khi thống nhất mô hình đo — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Đã có TRACKER-09 về ảnh cố định, phép chiếu covariance và LLT lỗi; bổ sung: noise gating hiện std_pos=0.02*h nhưng UKF update dùng 0.03*h. Khác biệt có thể có chủ đích, cần ghi rõ và đánh giá, không tự gọi là lỗi hay chỉ thay một hằng số.
- Hiện LLT đã được tính một lần/track, ngoài vòng detection; không ghi nhầm là đang phân rã lại từng cặp.
- Precompute z=[cx,cy,a,h] cho detection; cân nhắc giải nhiều RHS cùng lúc. Với S=L*L^T, có thể tính ||L^-1*innovation||^2 bằng một triangular solve thay vì solve S*y=innovation rồi dot; chỉ dùng sau khi LLT thành công và kiểm tra hữu hạn.
- Phối hợp TRACKER-11/12 để chỉ giải cặp cần thiết và tái sử dụng trong frame; đo trên Nano vì ma trận 4x4 nhỏ, overhead buffer có thể lấn lợi ích batching.
- Kiểm chứng: so D^2 với cách giải tham chiếu ở covariance SPD và gần suy biến, trường hợp sát ngưỡng gating; đo chất lượng ID nếu thay đổi mô hình/noise, không chỉ sai số số học.

### MATCH-06 — Đo và tối ưu kernel cosine, giữ kiểm soát sai số — P2 — Chưa làm

- Vị trí: compute_cosine_distance(), ba vòng lặp track/detection/feature.
- Chuẩn bị metadata hợp lệ và số chiều một lần cho từng feature thay vì kiểm tra lại từng cặp. Liên kết TRACKER-11 để loại class/cặp không hợp lệ trước dot, không tính ma trận đầy đủ nếu cascade chỉ cần một phần.
- Vòng hiện tại nhân hai float trước khi cộng vào double. Cân nhắc phiên bản Eigen/vector hóa tự động hoặc tích ma trận trên các feature đóng gói liên tục khi số cặp đủ lớn. Đo cả chi phí đóng gói, lấy subset và cấp phát; giữ đường xử lý nhỏ nếu cách tổng quát có overhead cao.
- Không mặc định chuyển cosine sang GPU trên Nano: có thể thêm chi phí launch/copy và cạnh tranh với inference; chỉ chọn nếu profiling chứng minh có lợi cho quy mô thực tế.
- Không tự bật fast-math hoặc giảm precision toàn hệ để tăng FPS: cần giữ cách xử lý NaN/Inf và kiểm tra các cặp sát ngưỡng. Thay thứ tự cộng/tích có thể đổi tie và assignment dù sai số metric nhỏ.
- Kiểm chứng: benchmark theo số cặp và 256 chiều, so với dot tham chiếu double, kiểm tra cặp sát ngưỡng/tie, IDF1/HOTA, latency p95 và FPS toàn hệ. Chưa có số đo kết luận phương án nào nhanh hơn trên Nano.

### MATCH-07 — Tính trước hình học hộp, bỏ phép tính lặp trong IoU/IoM — P2 — Chưa làm

- Vị trí: compute_iou_matrix(), box1.area() hiện được tính trong vòng j; box2.area() và góc dưới phải cũng lặp theo từng track.
- Tính trước x1/y1/x2/y2/area và trạng thái hợp lệ cho mỗi bbox; box track hiện đã được to_tlwh một lần/track, không ghi nhầm là chuyển đổi từng cặp. Chia sẻ metadata trong frame khi còn đúng trạng thái theo TRACKER-12.
- Có thể coi giao có chiều rộng/cao <=0 là cost 1 để bỏ các phép chia của hộp chỉ chạm nhau, sau khi đã xử lý bbox hữu hạn/hợp lệ. Đây không sửa vấn đề recovery nhận cost 1 (TRACKER-04).
- Sau khi xác thực kích thước dương và hữu hạn, định nghĩa chính sách mẫu số/epsilon theo thang dữ liệu; tránh thay epsilon làm cost vượt ngưỡng ngoài ý muốn. Compiler có thể đã hoist một phần phép tính, cần đo cả overhead metadata trước khi giữ thay đổi.
- Kiểm chứng: hộp rời, chạm, trùng, lồng nhau, rất nhỏ, cắt biên; raw metric và matches giữ trong dung sai nếu chỉ tối ưu tương đương. Thử thay chính sách IoM riêng theo MATCH-02.

## Kết quả đối chiếu Matching ngày 2026-11-07

- MATCH-01..05 đã có, giữ nguyên; thêm MATCH-06/07 cho kernel cosine và hình học tính lặp.
- Không tạo bản sao các vấn đề đã ghi: ngưỡng/unmatched (TRACKER-08), Mahalanobis ảnh cố định và LLT (TRACKER-09), buffer ma trận liên tục/tái sử dụng (TRACKER-06), loại cặp sớm (TRACKER-11), cache xuyên vòng (TRACKER-12).
- Ưu tiên chất lượng/tính đúng: MATCH-01/04, TRACKER-08/09 và MATCH-02. Ưu tiên tốc độ sau baseline: loại cặp vô ích, giảm cấp phát/copy, tối ưu Mahalanobis, mask thay set; chỉ tối ưu SIMD/metadata khi profiling cho thấy cần.
- Tiêu chí trước/sau: raw metrics và cặp ghép cho thay đổi tương đương; IDF1/HOTA, ID switches, FP/FN cho thay đổi chính sách; mean/p95 từng module và FPS toàn hệ trên cùng cấu hình Nano. Chỉ cập nhật ghi chú, chưa sửa mã thực thi, chưa chạy benchmark.

## Các mục từ ReidExtractor.hpp và ReidExtractor.cpp

### REID-02 — Clip crop bằng hai góc trước khi tính kích thước — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: extract(), clamp x/y về 0 nhưng vẫn dùng bbox.w/h gốc để tính ROI.
- Ví dụ x=-10,w=50: hộp thật kéo từ -10 đến 40, giao ảnh là [0,40]; code hiện lấy [0,50] khi ảnh đủ rộng, thêm 10 px không thuộc bbox. Tương tự ở biên trên; hộp hoàn toàn bên trái còn có thể tạo crop không tương ứng.
- Kiểm tra bbox hữu hạn, w/h dương, tính x2=x+w,y2=y+h rồi clip hai góc vào ảnh; thống nhất floor/ceil và kiểm tra ROI dương trước tạo cv::Rect. Kiểm tra trước cast float sang int để tránh đầu vào không biểu diễn được.
- Kiểm chứng: bbox sát/vượt bốn biên, hoàn toàn ngoài ảnh, tọa độ lẻ, kích thước nhỏ; so crop mong đợi và feature. Đây là sửa độ chính xác, không chỉ tăng FPS.

### REID-03 — Xác minh shape, dtype và kích thước buffer với engine — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Input đang cố định [1,3,128,128], output 256 float. TrtEngine copy số byte theo binding nhưng không biết capacity/type thật của host pointer.
- Kiểm tra số input/output, binding, layout, shape thực, dtype và byte size khi nạp; từ chối model không tương thích hoặc chuyển đổi đúng. Engine lớn hơn host buffer có nguy cơ vượt bộ nhớ; I/O HALF/INT8 không được coi như float chỉ vì host vector<float>.
- Tên engine FP16 không tự chứng minh I/O là HALF: phải đọc metadata. Tối ưu precision nội bộ và kiểu dữ liệu I/O là hai thuộc tính cần xác minh riêng.
- Batch/dynamic shapes cần sửa cả TrtEngine: code hiện chưa resolve shape động/profile và nhân thẳng dims có thể chứa -1. REID-01 không thể thực hiện chỉ bằng đổi kích thước vòng lặp.
- Kiểm chứng: engine mong đợi, khác chiều output, dtype I/O khác và dynamic batch; lỗi phải rõ trước suy luận.

### REID-04 — Đối chiếu tiền xử lý và feature với tham chiếu — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Code dùng resize 128x128, BGR->RGB, /255, mean/std ImageNet và layout CHW. tools/verify_unified_reid_colab.py có RGB, Resize(128,128), ToTensor và cùng mean/std; chưa đủ chứng minh interpolation/antialias hoặc engine output hoàn toàn tương đương.
- Dùng cùng crop để so tensor tiền xử lý, output trước/sau L2 và cosine với Python/ONNX tham chiếu; ghi rõ interpolation và việc graph có tự normalize output hay không.
- Không tự đổi resize sang letterbox hoặc kích thước khác để gọi là tăng chất lượng nếu không phù hợp huấn luyện. Feature suy luận thất bại hiện trả vector 0; liên kết TRACKER-10/MATCH-01 để đưa trạng thái hợp lệ rõ, kiểm tra norm và giá trị hữu hạn.
- TrtEngine::infer hiện không kiểm tra các kết quả CUDA/enqueue rồi vẫn trả true sau sync; phải phối hợp kiểm tra lỗi để caller không dùng output cũ/lỗi như feature mới.
- Kiểm chứng: retrieval/cosine trên crop chuẩn và IDF1/HOTA toàn pipeline; không chỉ kiểm tra feature có 256 phần tử.

### REID-05 — Giảm buffer tạm và lượt duyệt tiền xử lý sau profiling — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Điểm đã tốt: input/output_buffer được cấp phát một lần; crop=image(Rect) là ROI dùng chung dữ liệu, không clone toàn ảnh.
- Mỗi crop vẫn tạo resized/rgb, vector con trỏ host_inputs/host_outputs và bản sao output. Tái sử dụng scratch Mat/binding list hoặc API infer phù hợp; không loại bản sao output bằng tham chiếu tới buffer sẽ bị crop kế tiếp ghi đè.
- Cân nhắc API ghi trực tiếp vào vùng feature do caller sở hữu hoặc slice output batch, kèm kiểm tra capacity/dtype và lifetime. Nếu infer được ghi trực tiếp vào feature, phải giữ buffer sống/không resize cho đến khi GPU và copy hoàn tất; không coi move output_buffer là tối ưu miễn phí vì crop kế tiếp vẫn cần output buffer đúng kích thước.
- Cân nhắc đọc BGR trực tiếp và ghi các plane RGB để bỏ cvtColor trung gian; có thể gộp normalize thành pixel*scale+bias với hằng số theo kênh. So sai số với bản gốc, đo cả cấp phát và thời gian.
- Nếu chuyển preprocessing lên GPU hoặc dùng bộ nhớ host chuyên dụng, phải phối hợp TrtEngine, stream và ownership; không mặc định nhanh hơn trên Nano. Một extractor hiện có context/buffer dùng chung, không gọi song song trên cùng instance khi chưa đồng bộ hoặc tách tài nguyên.
- Kiểm chứng: cùng crop cho tensor/feature tương đương, không lệch stride khi ROI không liên tục; profile theo số detection. Hướng chính batch được giữ ở REID-01, không tạo mục trùng.

### REID-06 — Hợp đồng ảnh đầu vào và trạng thái lỗi không để lại feature cũ — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: preprocess_crop() dùng rgb.ptr<cv::Vec3b>(), giả định ảnh CV_8UC3 BGR; extract() return ngay nếu image.empty() nhưng không vô hiệu hóa feature đã có.
- VideoCapture hiện thường đáp ứng hợp đồng nhưng public API chưa kiểm tra rõ; ảnh grayscale, BGRA hoặc float không được diễn giải trực tiếp như Vec3b. Chọn từ chối với lỗi rõ hoặc chuyển đổi theo hợp đồng; kiểm tra ở ranh giới API, tránh lặp nhiều lần trong pixel loop.
- Phân biệt không có detection (no-op hợp lệ), ảnh/crop lỗi, engine lỗi và output feature lỗi. Không trả trạng thái thành công ngầm hoặc để feature frame trước trong detections được tái sử dụng khi extract thất bại; liên kết REID-04/TRACKER-10 để có trạng thái valid rõ và chính sách fallback.
- Feature hợp lệ phải có đúng 256 chiều theo engine đã xác minh, hữu hạn và norm đủ lớn. Không ép vector 0 thành feature hợp lệ. Nếu graph đã normalize, chỉ bỏ chuẩn hóa host khi hợp đồng đã được kiểm chứng và có kiểm tra đầu ra phù hợp.
- Kiểm chứng: CV_8UC3/ROI không liên tục hợp lệ, ảnh rỗng, gray/BGRA/float, crop lỗi, engine lỗi và detections có feature từ lần gọi trước; không có stale feature hoặc truy cập sai kiểu ảnh.

## Kết quả đối chiếu ReID ngày 2026-11-07

- REID-01..05 đã có. Bổ sung thiết kế micro-batch/ánh xạ/batch cuối và tiêu chí RAM/latency vào REID-01; làm rõ ownership output tại REID-05; thêm REID-06 về hợp đồng ảnh và stale feature.
- Ưu tiên chất lượng/tính đúng: REID-02/03/04/06; sau baseline, thử batch và tối ưu preprocessing/buffer theo REID-01/05.
- Không khẳng định tăng tốc nhờ thêm thread trên cùng extractor hoặc chỉ bỏ synchronize. Input/output/context đang được dùng lại; cần thiết kế ownership và dependency trước mọi bất đồng bộ.
- Các thay đổi tương đương so tensor/feature/cosine với tham chiếu; thay chính sách chọn crop hay giảm tần suất ReID phải đánh giá IDF1/HOTA, ID switches và FP/FN. Đo mean/p95 ReID, FPS toàn hệ và peak memory trên cùng cấu hình Nano. Chưa sửa code thực thi, chưa benchmark hoặc chứng minh mức cải thiện.

## Các mục từ YoloDetector.hpp và YoloDetector.cpp

### YOLO-01 — Xác minh contract engine và decoder thay vì dựa vào tên YOLO — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Người dùng đã xác nhận contract YOLO11n triển khai khớp các giả định dưới đây; không còn coi mismatch shape/layout là lỗi đã phát hiện. Phần chưa làm là guard metadata và capacity lúc chạy, cùng kiểm chứng khi thay artifact.
- Constructor cấp input [1,3,640,640], output [1,84,8400] float; postprocess giả định 4 tọa độ cx/cy/w/h theo pixel input, 80 class scores đã ở miền dùng được, không có objectness riêng, layout channel-first và chưa NMS.
- Comment gộp nhiều tên phiên bản model không chứng minh export thực tế có contract này. Kiểm tra metadata/graph/export, số binding, shape, dtype, layout, số class, class mapping, cách decode và output có NMS hay chưa. Tên phiên bản không đủ để chọn decoder.
- Phối hợp REID-03/TrtEngine về capacity/byte size và dynamic shape; output lớn hơn buffer có nguy cơ vượt bộ nhớ, dtype không khớp làm đọc sai.
- Kiểm chứng: so tensor và detection trước/sau NMS với model tham chiếu trên cùng ảnh. Từ chối contract không hỗ trợ bằng lỗi rõ; không đo FPS trên output bị giải mã sai.

### YOLO-02 — Sửa clip bbox theo hai góc và loại bbox lỗi — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: postprocess(), clamp x1/y1 rồi giữ w/scale,h/scale gốc. Lỗi tương tự REID-02: hộp [-10,40] có width 50 có thể bị đổi thành [0,50] thay vì [0,40]. Hộp hoàn toàn ngoài ảnh có thể bị ép thành hộp mỏng sát biên.
- Decode cả x1/y1/x2/y2 trong ảnh gốc, xác thực hữu hạn/chiều dương, clip hai góc và tính w/h từ góc đã clip; thống nhất tọa độ liên tục dùng giới hạn W/H và chuyển pixel khi vẽ.
- Kiểm tra scale hữu hạn/dương, score hợp lệ và bbox hữu hạn trước NMS; không dùng min/max như bộ lọc NaN. Bbox sai ảnh hưởng IoU/NMS, crop ReID và UKF.
- Kiểm chứng: vượt bốn biên, ngoài toàn ảnh, width/height âm hoặc 0, NaN/Inf; không sinh detection giả do clamp.

### YOLO-03 — Kiểm chứng letterbox và phép đổi ngược tọa độ — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Preprocess dùng r=min(640/W,640/H), round kích thước, padding trái/trên bằng chia nguyên, nền 114, BGR->RGB, /255 và CHW; chưa kiểm tra hợp đồng CV_8UC3 ở public API.
- So với preprocess/export tham chiếu, đặc biệt ảnh kích thước lẻ, padding dư 1 pixel, interpolation và metadata gain/pad thực dùng khi decode. Chênh nhỏ do làm tròn chưa tự là lỗi; tránh đổi sang gain_x/gain_y riêng nếu không khớp quy ước model tham chiếu.
- Với ảnh tỷ lệ cực đoan, round một chiều có thể về 0: từ chối/thiết kế kích thước hợp lệ trước resize. Include trực tiếp <cmath> cho std::round thay vì dựa vào header gián tiếp.
- Kiểm chứng: ảnh ngang/dọc/vuông, kích thước lẻ, ảnh rất hẹp; round-trip tọa độ và detection tương đương tham chiếu.

### YOLO-04 — Giảm preprocessing và cấp phát tạm sau profiling — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Input/output vector đã được tạo một lần. Mỗi frame còn tạo resized/padded/rgb và vector con trỏ binding; tái sử dụng scratch buffer, hoặc đọc BGR và ghi RGB/CHW để bỏ cvtColor trung gian. Giữ đúng vùng padding và giá trị nền giữa các frame.
- Có thể tối ưu fill tensor nền/ghi phần ROI hoặc cân nhắc GPU preprocessing, nhưng phải đo cả copy, đồng bộ và cạnh tranh với inference; không mặc định có lợi trên Nano.
- Kiểm chứng: so tensor input trong dung sai với bản tham chiếu, đặc biệt pixel padding; đo preprocess, inference và toàn frame riêng theo PROF-01.

### YOLO-05 — Tối ưu decode và NMS nhưng làm rõ thay đổi chính sách — P2 — Chưa làm

- Decoder hiện quét 80 score cho từng 8400 vị trí, lấy argmax toàn bộ rồi chỉ giữ class 0/2. Chỉ đọc score 0/2 sẽ đổi hành vi khi class khác thắng, không phải tối ưu tương đương. Có thể kiểm tra trước max(score0,score2)<threshold để bỏ sớm vị trí không có khả năng được giữ nếu scores hữu hạn và ngưỡng hợp lệ, vẫn giữ argmax đầy đủ cho ứng viên còn lại.
- Truy cập hiện đi theo vị trí rồi class trong layout [84,8400], nhảy 8400 float giữa hai class. Thử quét liên tục theo class để cập nhật max_score/max_cls cho các vị trí, hoặc quét score 0/2 trước để lập tập ứng viên nhỏ. Đo cả buffer metadata và bước lấy subset; giữ quy tắc tie của bản hiện tại nếu muốn tương đương, không mặc định transpose toàn output sẽ nhanh hơn.
- NMS sort theo score, suppression chỉ trong cùng class; worst-case so sánh bậc hai theo số candidate. Cân nhắc nhóm theo class, tính trước area/góc, reserve vector, dùng move/swap thay dets=keep và tái sử dụng scratch; feature lúc này thường rỗng nên không ghi nhầm NMS đang copy 256 chiều mỗi detection.
- Candidate top-K/max detections, tăng confidence, đổi input resolution hoặc NMS trên GPU/engine là các thay đổi cần đánh giá chất lượng và contract riêng. Top-K có thể bỏ vật thể thật, resolution khác kéo theo engine/output shape/scale khác; không gọi đây là tăng FPS miễn phí.
- Đối chiếu NMS trước/sau clip theo pipeline tham chiếu: code hiện clip trước NMS, thay thứ tự có thể đổi IoU và tập detection. Kiểm tra tie score và trường hợp chen lấn cùng class.
- Kiểm chứng: candidate count trước/sau lọc, thời gian decode/NMS, detection precision/recall và IDF1/HOTA toàn hệ; confidence/NMS threshold ảnh hưởng cả tải ReID lẫn FP/FN, chọn trên validation riêng.

### YOLO-06 — Phân biệt inference lỗi với frame không có detection — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: detect() trả {} cho ảnh rỗng, engine không hợp lệ hoặc infer trả false; cùng kiểu kết quả với inference thành công không thấy vật thể.
- Nếu main coi mọi danh sách rỗng là observation thành công, engine lỗi có thể làm track mất dấu/xóa ID mà không thấy nguyên nhân. TrtEngine hiện còn bỏ qua nhiều mã lỗi CUDA/enqueue; sửa phối hợp wrapper.
- Trả status/exception theo chính sách rõ và ghi số frame inference lỗi; quyết định dừng hoặc xử lý frame thiếu quan sát theo timestamp, không tái dùng output cũ. Không giữ track vô thời hạn khi inference liên tục lỗi.
- Kiểm tra ảnh CV_8UC3 BGR, kích thước hợp lệ và ngưỡng finite trong miền phù hợp tại ranh giới API; reject rõ thay vì diễn giải dữ liệu sai kiểu. Nếu input không hợp lệ, không đưa vào thống kê benchmark thành công.
- Kiểm chứng: frame hợp lệ không vật thể, ảnh rỗng/sai kiểu, engine không nạp được và lỗi runtime mô phỏng; log/status phân biệt đúng, chính sách vòng đời và tổng số frame benchmark có ý nghĩa.

## Kết quả đối chiếu YOLO ngày 2026-11-08

- YOLO-01..05 đã có; thêm chi tiết truy cập score theo layout ở YOLO-05 và YOLO-06 về trạng thái lỗi, hợp đồng input và ngưỡng.
- Sửa tính đúng trước: output contract, clip hai góc/loại bbox lỗi, kiểm chứng letterbox và truyền lỗi inference. Tối ưu giữ hành vi: scratch buffer, gộp preprocessing, bỏ sớm candidate chắc chắn không đạt, cải thiện truy cập score và NMS.
- Giảm resolution, giới hạn top-K, đổi class policy, đổi confidence/NMS hoặc engine-NMS cần được đánh giá như thay đổi chất lượng; không kết luận có lợi từ FPS detector đơn lẻ khi tải ReID/Tracker và recall đổi theo.
- Đo mean/p95 preprocess/infer/decode/NMS, số candidate trước/sau NMS, FPS toàn hệ, precision/recall detection và IDF1/HOTA/ID switches. Chỉ cập nhật tài liệu, chưa sửa code thực thi hoặc có benchmark Nano.

## Các mục từ TrtEngine.hpp và TrtEngine.cpp

### TRT-01 — Khởi tạo có kiểm tra lỗi và rollback đầy đủ — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- init_engine chưa kiểm tra tellg/size/read, runtime null, context null, cudaStreamCreate và cudaMalloc trước is_valid=true. runtime null hiện còn bị dereference ngay khi deserialize.
- Xác thực file không rỗng, kích thước biểu diễn được và đọc đủ; kiểm tra từng API. Chỉ công bố engine hợp lệ sau khi context/stream/metadata/buffer đều thành công. Dùng RAII/rollback để giải phóng tài nguyên đã tạo khi bước sau thất bại; destructor không ném exception.
- Kiểm chứng: file thiếu/rỗng/hỏng, runtime/context thất bại, cấp phát thất bại có mô phỏng; không crash/leak và status báo đúng. Đường Dummy là không inference, không dùng làm benchmark GPU thành công.

### TRT-02 — Hợp đồng buffer có kiểu/kích thước và shape cụ thể — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Liên quan REID-03/YOLO-01: vector<void*> không mang capacity/dtype, infer bỏ qua input/output thiếu nhưng vẫn enqueue. Input thiếu có thể dùng lại dữ liệu GPU từ lần trước; output thiếu không được sao về nhưng vẫn báo thành công.
- Yêu cầu đủ binding cần thiết và pointer hợp lệ, kiểm tra byte capacity/dtype/format/shape; lập mapping binding rõ theo tên hoặc metadata đã xác minh. get_input_size/output_size trả byte, không phải số phần tử, và 0 hiện dùng cả cho index không hợp lệ.
- Không nhân thẳng dimensions âm/0 hoặc có overflow size_t. Engine dynamic cần chọn profile, đặt shape context, resolve output shape rồi mới tính buffer; engine implicit batch cần đường thực thi đúng hoặc từ chối rõ vì code hiện dùng enqueueV2.
- Dtype hiện mặc định elem_size=4 cho mọi loại không HALF/INT8; phải hỗ trợ minh bạch hoặc reject loại khác. Format vectorized có thể có padding nên tích dimensions*element size chưa đủ; chỉ chấp nhận format tuyến tính đã xác minh hoặc tính allocation theo format đúng.
- Kiểm chứng: engine static đúng, dynamic/batch, format/dtype khác, binding thiếu, pointer null, host buffer nhỏ; không vượt bộ nhớ hay dùng dữ liệu cũ.

### TRT-03 — Truyền lỗi inference về caller trước khi đọc output — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- infer hiện không kiểm tra cudaMemcpyAsync, enqueueV2, cudaStreamSynchronize rồi return true. Phải kiểm tra lỗi enqueue/copy và lỗi bất đồng bộ lúc chờ, phân biệt giai đoạn lỗi trong log/status.
- Không cho YOLO/ReID decode output cũ/lỗi. Nếu fail sau khi đã submit công việc, xử lý phần đang chạy và lifetime buffer có chủ đích trước return/cleanup; không giải phóng/tái dùng ngay tài nguyên còn in-flight.
- Phối hợp YOLO-06/REID-06 và main về dừng/fallback và frame bị lỗi; không chỉ thêm log nhưng vẫn trả true.
- Kiểm chứng: lỗi runtime mô phỏng, output cũ từ lần thành công trước; caller không coi dữ liệu cũ là observation mới.

### TRT-04 — Làm rõ API blocking và thiết kế bất đồng bộ theo dependency — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- CUDA operations được enqueue cùng stream nhưng infer chờ cudaStreamSynchronize trước return, nên API hiện blocking đối với caller; comment trong header chưa phản ánh điều này.
- Không đơn giản bỏ sync: caller YOLO đọc output ngay, ReID tái dùng input/output/context ngay cho crop tiếp. Muốn overlap cần submit/wait hoặc event/ticket, buffer riêng cho công việc in-flight và đúng lifetime, cùng context phù hợp concurrency.
- Ưu tiên micro-batch ReID (REID-01), rồi đo CPU/GPU idle trước khi thêm stream/context; không mặc định nhiều stream nhanh hơn trên Nano. Không chuyển YOLO/ReID sang nhiều frame chờ batch mà bỏ qua độ trễ tracking.
- Kiểm chứng: timeline Nsight và output tương đương; latency p95, FPS toàn hệ, memory và frame order. Chờ đúng dependency thay vì thêm cudaDeviceSynchronize ở mọi bước.

### TRT-05 — Đo bộ nhớ host và chi phí truyền dữ liệu trên thiết bị đích — P2 — Chưa làm

- Caller hiện dùng std::vector, không bảo đảm pinned host memory. Tên cudaMemcpyAsync không bảo đảm mọi lời gọi không block host; hành vi phụ thuộc loại bộ nhớ/hướng copy.
- Cân nhắc buffer host pinned/mapped hoặc pipeline giữ dữ liệu trên GPU khi phù hợp; đánh giá trên Nano thay vì áp kết luận từ GPU rời. RAM dùng chung không tự làm mọi cudaMemcpy miễn phí hoặc tự loại nhu cầu đồng bộ.
- Giữ buffer cấp phát lâu dài, đo chi phí CPU truy cập và memory pressure; không cấp phát pinned theo crop hoặc pin toàn bộ dữ liệu một cách mặc định.
- Kiểm chứng: Nsight cho H2D/D2H, host stalls, inference, preprocess và tổng frame; kiểm tra correctness và memory footprint trước/sau.

### TRT-06 — Quyền sở hữu tài nguyên, copy và tương thích phiên bản — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Lớp sở hữu raw runtime/engine/context/stream/device pointers và có destructor nhưng chưa cấm copy; implicit copy có thể nhân bản con trỏ sở hữu và dẫn đến double free. Xóa copy constructor/assignment; chỉ triển khai move nếu thật sự cần, chuyển ownership đầy đủ và vô hiệu hóa nguồn.
- Dùng RAII phù hợp phiên bản TensorRT/CUDA đích; bảo đảm công việc dùng tài nguyên đã hoàn tất trước hủy, kể cả đường lỗi. Không suy luận cudaStreamDestroy là một điểm host-wait thay cho chính sách lifetime rõ.
- Code dùng binding APIs, enqueueV2 và destroy theo phong cách API đang có; xác minh JetPack/TensorRT thực trên Nano trước khi chọn cách hủy/API. Không thay máy móc bằng API của phiên bản mới mà môi trường đích chưa hỗ trợ.
- Kiểm chứng: khởi tạo/hủy bình thường và từng giai đoạn thất bại; compile-time không copy được, sanitizer/leak checks khi môi trường hỗ trợ, build với SDK đích.

Nguồn kỹ thuật đối chiếu cho luồng stream/shape/format (cần dùng bản tài liệu khớp SDK đích khi triển khai):
- https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/api-sync-behavior.html
- https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/api/c_api/classnvinfer1_1_1_i_execution_context.html
- https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/developer-guide/index.html

## Các mục từ CMC.hpp và CMC.cpp

### CMC-01 — Kiểm tra chất lượng transform trước khi áp cho toàn bộ track — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- apply chỉ kiểm tra H_est không rỗng và shape 2x3; chưa kiểm tra hữu hạn, inlier count/ratio, phân bố không gian, reprojection residual hoặc scale/rotation/translation bất thường.
- Optical flow chỉ giữ status==1, chưa kiểm tra err, điểm trong ảnh hoặc forward-backward consistency. RANSAC không tự chứng minh điểm thuộc nền tĩnh.
- Định nghĩa quality/status và fallback khi không tin cậy, giữ xử lý prev_pts/prev_gray đồng nhất. Identity hiện dùng cho cả không chuyển động và không ước lượng được; không coi hai trường hợp có độ chắc chắn như nhau.
- Kiểm chứng: ảnh mờ, thiếu texture, rung mạnh, cảnh cắt, vật thể lớn chuyển động; đo residual và ID switches. Forward-backward thêm chi phí LK, phải đánh giá chất lượng và thời gian.

### CMC-02 — Giảm điểm trên vật thể động và làm rõ mask nắp capo — P1 — Chưa làm

- extract_new_pts chỉ che đáy 20% và vòng tròn quanh điểm cũ; chưa loại vùng xe/người chuyển động. Một vật thể lớn có thể chiếm đa số điểm và kéo H theo nó.
- Mask 20% chỉ áp khi chọn điểm mới; điểm đã theo dõi có thể đi vào vùng này. Quy định mask áp cho selection hay cả giữ điểm, cho phép cấu hình theo vị trí camera thay vì coi mọi nguồn đều có nắp capo.
- Có thể dùng detection/track để loại vùng động, hoặc chọn điểm nền phân bố theo lưới; cần chú ý main hiện chạy CMC trước YOLO. Đổi thứ tự, dùng thông tin frame trước hoặc chạy song song có dependency khác, phải đánh giá độ trễ và vùng mask ở đúng hệ tọa độ.
- Kiểm chứng: nền tĩnh với xe/người lớn đi qua, camera cố định/di chuyển, cảnh ít nền; so H và chất lượng tracking, không mặc định mask càng rộng càng tốt.

### CMC-03 — Quy định hệ tọa độ của tham số sau resize — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- min_distance=30 hiện là pixel ảnh nhỏ vì goodFeaturesToTrack và circle dùng curr_gray. Với scale 0.35, khoảng cách tương đương xấp xỉ 85.7 px ảnh gốc, không phải 30 px gốc.
- RANSAC đang dùng tham số mặc định; reprojection threshold được áp trên điểm ảnh nhỏ. Khi đổi scale_factor, giữ nguyên ngưỡng pixel nhỏ sẽ đổi độ nới lỏng tương đương trên ảnh gốc. Ghi rõ đơn vị và cấu hình các ngưỡng nhất quán.
- Chia translation cho scale_factor đúng cho mô hình resize đồng đều theo hệ tọa độ đang giả định; kiểm chứng sai khác do kích thước resize làm tròn. Nếu đổi resize/crop hoặc scale hai chiều, phải đổi toàn transform theo phép đổi hệ tọa độ tương ứng, không chỉ chia tx/ty tùy tiện.
- Kiểm chứng: transform tổng hợp translation/rotation/scale và nhiều kích thước ảnh/scale; đối chiếu warp điểm với ảnh gốc trước khi đưa vào UKF.

### CMC-04 — Reset/validate trạng thái khi nguồn hoặc cấu hình đổi — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- apply chưa kiểm tra CV_8UC3, kích thước frame so với prev_gray, scene/sequence đổi, scale_factor hữu hạn/dương, max_corners và các tham số detector hợp lệ. Kích thước khác có thể làm LK lỗi; stream mới cùng kích thước vẫn cần reset logic.
- Main cần reset CMC cùng Tracker khi chuyển sequence. Ảnh rỗng hiện return identity nhưng giữ frame trước, nên frame sau có thể là bước qua khoảng trống thời gian; cần chính sách timestamp/reset rõ.
- min_pts_thresh=int(max_corners*0.4) có thể bằng 0 khi max_corners nhỏ; nếu prev_pts rỗng thì điều kiện size<threshold không kích hoạt reseed. Bắt buộc reseed khi rỗng, chọn ngưỡng tối thiểu hợp lệ và từ chối cấu hình không đủ điểm theo chính sách estimator hiện tại (>=4 trước RANSAC).
- Kiểm chứng: video mới, resolution đổi, frame rỗng xen kẽ, tham số lỗi, mất toàn bộ điểm và max_corners nhỏ; không kẹt identity hoặc gọi OpenCV với dữ liệu không hợp lệ.

### CMC-05 — Tối ưu LK, refresh và buffer theo profiling — P2 — Chưa làm

- Đã có giảm ảnh scale=0.35, giới hạn 100 điểm và chỉ refresh khi <40%; không mô tả nhầm là detect corner đầy đủ mọi frame.
- Đo riêng resize/gray, LK, RANSAC, refresh và số điểm/inliers. Điều chỉnh scale, maxCorners, winSize/maxLevel/criteria LK, RANSAC maxIters/refineIters là đánh đổi chất lượng/thời gian; không khẳng định giảm mọi tham số sẽ cải thiện toàn hệ.
- Tái sử dụng Mat/vector/mask; reserve vừa đủ, dùng swap/move các danh sách new_pts/inlier_pts khi ownership phù hợp. Mask chỉ cần tạo khi refresh, code hiện đã như vậy. prev_gray=curr_gray là shared ownership ref-count, không clone toàn ảnh.
- Có thể thử gray trước resize để giảm dữ liệu resize, nhưng kết quả có thể khác do thứ tự làm tròn/interpolation; kiểm chứng output. Nếu dùng double-buffer scratch, tránh ghi đè prev_gray còn dùng cho LK vì Mat assignment đang chia sẻ dữ liệu.
- Không bỏ CMC theo chu kỳ mà mặc định H=identity: track vẫn cần transform giữa đúng hai frame. Nếu làm thưa phải thiết kế frame mapping/composition và đánh giá drift.
- Kiểm chứng: latency mean/p95, số điểm, tần suất refresh, residual và IDF1/HOTA trên cảnh rung/ít texture; tách tối ưu buffer giữ hành vi và chỉnh tham số.

### CMC-06 — Hợp đồng transform với UKF và giới hạn mô hình — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- estimateAffinePartial2D trả mô hình 4 bậc tự do (translation, rotation, uniform scale), không phải affine 6 bậc tự do hay homography. Không kỳ vọng mô hình duy nhất mô tả chính xác mọi độ sâu/parallax.
- H từ valid_prev sang valid_curr; UKF hiện áp H lên trạng thái track trước bước chuyển động. Kiểm chứng hướng biến đổi, quy ước vận tốc đã bù camera và tránh bù hai lần.
- UKF hiện biến đổi một số block covariance riêng, không toàn bộ tương quan chéo; h/gamma và velocity có cách scale khác. Cần rà soát khi đọc UKF, không tự sửa CMC thành inverse để che lỗi mô hình ở phía nhận.
- Kiểm chứng: camera tịnh tiến/quay/zoom tổng hợp với vật thể đứng yên và có chuyển động độc lập; kiểm tra mean và covariance của track cùng gating.

Nguồn API đối chiếu:
- https://docs.opencv.org/4.11.0/dd/d1a/group__imgproc__feature.html
- https://docs.opencv.org/4.13.0/dc/d6b/group__video__track.html
- https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

## Các mục từ UKF.hpp và UKF.cpp

### UKF-01 — Giảm phân rã eigen lặp, không bỏ kiểm tra ổn định số — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Theo đường predict hiện tại có 4 lần SelfAdjointEigenSolver: enforce P đầu, enforce Q, sqrt P, enforce P_pred. Update có 4 lần: enforce R, sqrt P, enforce Pzz, enforce P cuối. Một track predict+update có 8 lần, chưa tính Matching và initiate.
- Q, R và P khởi tạo là ma trận đường chéo đã xây từ phương sai; nếu input hữu hạn/hợp lệ, có thể chặn từng diagonal theo cùng min_eig thay vì phân rã eigen toàn ma trận. Không bỏ floor đang có vì sẽ thay noise của thành phần nhỏ.
- Có thể tái sử dụng decomposition từ bước repair để tạo sigma root trong predict nếu P không đổi; update cần tính lại sau predict và sau soft reboot của Track. Cân nhắc fast path LLT cho covariance hợp lệ và eigen repair có điều kiện, có đếm số lần repair.
- Đổi spectral root V*sqrt(D) sang Cholesky L đổi hướng sigma points. Dù cùng tái tạo covariance, các moment sau biến đổi phi tuyến có thể khác; phải đánh giá accuracy, không gọi mọi thay root là tối ưu tương đương.
- Kiểm chứng: tái tạo mean/covariance từ sigma, covariance SPD/ill-conditioned, thời gian từng decomposition và quality tracking. Không ép float/fast-math hoặc bỏ repair chỉ để tăng FPS.

### UKF-02 — Thay inverse bằng solve có kiểm tra — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Vị trí: update(), K=Pxz*Pzz.inverse(). Khi Pzz SPD, phân rã phù hợp rồi solve Pzz*K^T=Pxz^T thay vì hình thành inverse.
- Kiểm tra decomposition success/finite và đường fallback theo TRACK-05; có thể chia sẻ dự đoán phép đo/gating với Matching theo TRACKER-09 nhưng lưu ý Track soft reboot sửa P trước update, phải vô hiệu cache đúng lúc.
- Kiểm chứng: gain, innovation, mean/P so với tham chiếu double trong dung sai, trường hợp gần suy biến; benchmark ma trận 4x4 vì compiler có đường inverse nhỏ tối ưu, chưa khẳng định solve luôn nhanh hơn nhưng cần ưu tiên ổn định số.

### UKF-03 — Fallback SPD, solver status và phạm vi trạng thái — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- enforce_spd fallback chỉ cộng min_eig*I khi eigen solver thất bại; không bảo đảm đầu ra SPD/hữu hạn nếu đầu vào NaN/Inf hoặc sai nặng. Hai đường sinh sigma chưa kiểm tra es.info().
- Cần status/fallback có kiểm soát và commit state chỉ sau kiểm tra theo TRACK-05. floor covariance có đơn vị chung cho nhiều thành phần khác đơn vị, cần kiểm chứng và đếm repair để phát hiện mô hình không ổn.
- transition h*exp(gamma*dt) có thể overflow/underflow; sigma có thể có h/a không dương ngay cả khi mean hợp lệ. Không sửa bằng clamp mọi sigma tùy tiện; thiết kế miền trạng thái/mô hình hoặc từ chối/khôi phục có đánh giá ảnh hưởng moment.
- fps hiện chỉ kiểm tra >0: inf cho dt=0, NaN rơi về fallback 0.1. Kiểm tra finite và miền dt; liên kết MAIN-04 về timestamp nguồn.
- Kiểm chứng: state/covariance không hữu hạn, gamma cực trị, bbox nhỏ, miss dài, fps lỗi; không đẩy NaN hoặc bbox âm xuống matching/output.

### UKF-04 — Phép đo clip và sentinel -1000 có thể làm lệch moment — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- measurement_function clip theo 1242x375 và trả [-1000,-1000,a,h] khi hộp ngoài ảnh/rỗng; liên quan TRACKER-09 về kích thước và projection gating.
- Nếu chỉ một số sigma ra ngoài ảnh, sentinel tham gia z_pred/Pzz/Pxz như phép đo thật, có thể kéo mean và innovation rất xa. Trọng số trung tâm âm không tự là lỗi, nhưng kết hợp bước nhảy clip/sentinel cần kiểm chứng.
- Định nghĩa observation model phù hợp hộp bị cắt/không quan sát được; không đơn giản bỏ sigma rồi dùng nguyên weights hoặc thay sentinel bằng 0. Có thể thử mô hình đo không clip kết hợp xử lý occlusion/biên riêng, nhưng phải đánh giá thay đổi chất lượng.
- Kiểm chứng: track áp sát/vượt biên với covariance nhỏ/lớn, sigma hai bên biên; so projected moments và IDF1/HOTA.

### UKF-05 — CMC cần biến đổi covariance toàn trạng thái và đúng ý nghĩa gamma — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Liên quan CMC-06: code chỉ biến đổi block vị trí 2x2 và vận tốc 2x2, giữ cross-covariance khác và phương sai h/gamma dù mean h/gamma được scale. Cần Jacobian J của phép đổi state đã định nghĩa và P'=J*P*J^T, kèm mô hình bất định H nếu thiết kế yêu cầu.
- gamma là hệ số h(t+dt)=h*exp(gamma*dt), đơn vị 1/time; không mặc định gamma phải nhân scale ảnh như h. Vận tốc hiện chỉ quay qua R_rot, không scale; phải định nghĩa velocity trong hệ tọa độ nào trước khi chọn công thức.
- R_rot=A/(scale+1e-6) làm H=identity vẫn giảm velocity rất nhỏ mỗi lần predict; sau khi loại scale suy biến và xác thực transform, cân nhắc phép chuẩn hóa không tạo drift identity. Không dùng abs(det) để biến mọi affine lỗi thành transform hợp lệ.
- H hiện chỉ kiểm tra shape, chưa type CV_64F/finite/quality. H từ CMC hiện đúng type nhưng public API cần contract; không cho transform lỗi phá mọi Track.
- Kiểm chứng: identity không đổi mean/P ở riêng bước CMC, translation/rotation/scale tổng hợp và covariance có cross terms; tránh bù camera hai lần.

### UKF-06 — Đồng nhất noise và bước thời gian, ổn định chuyển động gần omega=0 — P1 — Chưa làm

- transition dùng dt nhưng Q chỉ phụ thuộc h, không dt. Khi FPS/timestamp thay đổi, giữ nguyên noise mỗi bước thay mức bất định theo thời gian. Xác định noise rời rạc/continuous và scale/cross terms theo mô hình, không tự nhân tất cả Q với cùng một lũy thừa dt.
- Nhánh abs(omega)<1e-4 dựa omega thay vì độ lớn góc omega*dt; biểu thức (1-cos(omega*dt))/omega có thể mất chính xác gần 0. Cân nhắc biểu thức sinc/series ổn định theo góc và kiểm chứng liên tục hai phía ngưỡng.
- Noise position/velocity theo h, P vận tốc ban đầu lớn (10h)^2 và alpha/beta/kappa là tham số mô hình cần tuning validation; không giảm noise chỉ để giảm sửa SPD mà bỏ qua chất lượng.
- Kiểm chứng: dt khác nhau và dt=0 trong kiểm thử riêng theo hợp đồng, chuyển động thẳng/quay, omega hai dấu gần 0, phóng to/thu nhỏ và mất dấu; so sai số dự đoán cùng consistency/ID metrics.

### UKF-07 — Tách các helper và đặt tên để tối ưu an toàn — P3 — Chưa làm

- Sinh sigma lặp trong predict/update; gom helper trả root/sigma/status để tránh hai đường sửa lỗi khác nhau. Local gamma=sqrt(n+lambda) khác state gamma=x(7); đổi tên local thành sigma_scale để tránh nhầm nghĩa.
- Eigen đã dùng matrix kích thước cố định, không mô tả nhầm mọi phép toán là cấp phát động. Wm/Wc bất biến theo config có thể dùng chung/cache nhưng chi phí khởi tạo không phải mặc định nút thắt mỗi frame.
- Giữ các tham số và projected measurement trong API rõ ràng để Matching không sao chép mô hình noise/clip lệch UKF. Chưa dùng square-root UKF hoặc mô hình đơn giản hơn chỉ vì muốn giảm dòng code; đó là thay đổi thuật toán cần đo riêng.

Nguồn Eigen đối chiếu: https://eigen.tuxfamily.org/dox/group__TutorialLinearAlgebra.html ; https://eigen.tuxfamily.org/dox/classEigen_1_1SelfAdjointEigenSolver.html

## Các mục từ third_party/Hungarian.hpp và Hungarian.cpp

### HUNG-01 — Validate ma trận và giới hạn số thay vì dựa vào INF=1e9 — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Solve đọc kích thước hàng đầu rồi truy cập các hàng khác không kiểm tra rectangular/finite; size_t còn được cast sang int. Liên quan MATCH-04, xác thực ở ranh giới API và xác định trách nhiệm caller/solver.
- minv/delta dùng sentinel 1e9 và cập nhật bằng so sánh strict. Cost/reduced cost ở ngoài phạm vi giả định, NaN/Inf hoặc phép trừ overflow có thể phá cập nhật slack/way và kết quả tổng cost. 1e9 không là vô cực toán học; 1e5 cấm ghép hiện tại nằm dưới sentinel nhưng không tạo hợp đồng tổng quát cho mọi input.
- Quy định miền cost hỗ trợ, sentinel theo phạm vi đã kiểm chứng và nhánh kiểm tra không chọn được cột (j1=0) trước tiến bước; nếu dùng numeric infinity thì vẫn phải ngăn phép toán inf-inf, input bị cấm và không có đường hợp lệ. Không chỉ thay literal là coi đã sửa mọi vấn đề.
- Kiểm chứng: 0x0, nx0, hàng lệch chiều, negative/zero costs nếu hỗ trợ, rất lớn, NaN/Inf, toàn cặp cấm; so assignment và sum cost tính trực tiếp. Với ma trận nhỏ dùng brute force làm oracle.

### HUNG-02 — Bỏ bản sao ma trận không cần thiết — P2 — Chưa làm

- Solve tạo C=costMatrix ngay, dù thuật toán không sửa các phần tử C; nếu nRows>nCols, còn overwrite bằng ma trận chuyển vị rồi chép lần nữa.
- Với nRows<=nCols có thể đọc ma trận đầu vào qua const reference/view. Với nhánh transpose chỉ tạo bản chuyển vị cần thiết hoặc thử accessor/view đảo chỉ số; so locality và overhead accessor.
- Phối hợp TRACKER-06 về buffer liên tục và TRACKER-11 về thu nhỏ/tách bài toán. Giữ mapping assignment về hệ chỉ số gốc và tie policy khi thay layout.
- Kiểm chứng: input không bị sửa, ma trận vuông và hai kiểu chữ nhật, latency/cấp phát/peak memory, tổng cost như oracle.

### HUNG-03 — Tái sử dụng workspace và bỏ cấp phát mỗi hàng — P2 — Chưa làm

- u/v/p/way được tạo mỗi Solve; minv/used tạo mỗi vòng i. Có thể tạo minv/used một lần và fill cho từng hàng; dùng workspace theo caller/instance khi cần giữ capacity qua các lần gọi.
- Nếu workspace dùng chung, phải quản lý thread safety; không biến static mutable buffer toàn cục thành tối ưu gây race. Cân nhắc mask byte thay vector<bool> nếu profiling chứng minh có lợi, không mặc định bit packing chậm hơn.
- Độ phức tạp phần giải cho n=min(rows,cols)<=m=max(rows,cols) là O(n^2*m), tương ứng O(N^3) khi vuông; giảm kích thước bài toán thường đáng ưu tiên trước chỉnh vòng lặp nhỏ.
- Kiểm chứng: nhiều lần Solve khác kích thước liên tiếp, không để stale way/slack/used; đo theo phân bố bài toán matching thực tế.

### HUNG-04 — Dọn khai báo cũ và kiểm chứng tie/mục tiêu ghép — P3 — Chưa làm

- Hungarian.hpp còn các khai báo private assignmentoptimal/buildassignmentvector/computeassignmentcost/step2a..step5; Hungarian.cpp hiện chỉ định nghĩa Solve theo shortest augmenting path, không gọi các hàm đó. Đây là khai báo không dùng, chưa phải lỗi link vì không được tham chiếu; dọn để tránh nhầm triển khai.
- Solver không biết class, cosine gate, recovery hoặc max_age. Nó ghép hết phía nhỏ hơn theo chi phí được đưa vào, không tự hiểu sentinel là cạnh không tồn tại; liên kết TRACKER-08/MATCH-04 cho unmatched và valid mask.
- Các phép so sánh < cùng thứ tự duyệt hiện tạo tie policy cụ thể. Khi đổi sort/layout/vector hóa/solver, nghiệm cùng tổng cost có thể ghép ID khác; cần kiểm tra tie và tiêu chí xác định khi đánh giá tracking.
- total_cost=-v[0] là tổng của bài toán solver, chưa phải tổng matches được wrapper giữ sau lọc. Không đưa nó vào báo cáo chất lượng như chi phí các cặp cuối nếu đã loại thêm cặp.
- Kiểm chứng: tổng cost trực tiếp, ties, ma trận toàn bằng nhau, transpose mapping và trường hợp valid/unmatched; so class/ID ở tầng Tracker thay vì chỉ kiểm tra tổng cost.

## Bổ sung rà soát toàn dự án ngày 2026-11-08

### SYS-01 — Chốt đúng Nano Maxwell và SDK/precision — P1 — Chưa làm

- cpp/README.md hiện ghi JetPack 5.x cho Nano; development_plan.md đề xuất FP16/INT8 và >60 FPS chưa có bằng chứng baseline Nano.
- Nano Maxwell là CC5.3, dùng stack JetPack4 tương thích board. Chọn FP32 reference và thử TensorRT FP16; không dựa vào đường INT8/Tensor Core/DLA của Xavier/Orin. Không nhầm Orin Nano.
- CUDA10.2 nvcc hỗ trợ dialect đến C++14 theo tài liệu; .cu cần cấu hình riêng với .cpp C++17. Pin SDK/compiler trước thiết kế API/build.
- Nguồn: NVIDIA JetPack/FAQ, legacy GPU, Nano INT8 forum và NVCC10.2 được dẫn tại mục 14 của JETSON_OPTIMIZATION_PLAN.md.

### SYS-02 — Đồng bộ hợp đồng Python/C++ trước so benchmark — P1 — Chưa làm

- Python detector dùng 960x288/NMS0.30, C++ dùng 640x640/NMS0.45; tên model/precision, cosine threshold, cascade, recovery, clamp vận tốc và CMC cũng khác nhau.
- Dùng config/manifest chung, cùng artifact/shape/preprocess để tạo fixture parity. Python là reference cần sửa/kiểm chứng, không mặc định gold standard. C++ đang chưa có reader/writer/eval đầy đủ.
- Kiểm chứng: cùng frame/crop, đối chiếu từ tensor/output/features đến assignments/state và kết quả evaluator; tách khác biệt có chủ đích khỏi lỗi port.

### SYS-03 — Python cascade chưa loại detection đã ghép giữa các level — P1 — Hoãn (ngoài phạm vi C++)

- src/tracker/tracker.py gom matched_v1 trong vòng level rồi chỉ remove unmatched sau khi hết cascade; cùng detection có thể được nhiều track ở các level khác nhau chọn.
- Cập nhật unmatched sau từng level hoặc có mask dành chỗ/ánh xạ bất biến; bảo đảm một detection/track chỉ có một cặp trong frame. Không port lỗi này vào C++ vốn đang cập nhật unmatched từng level.
- Kiểm chứng: hai track có time_since_update khác nhau cùng muốn một detection, output chỉ có một owner; kiểm tra cả các vòng fallback.

### SYS-04 — Python UKF khởi tạo covariance vận tốc bị ghi đè — P1 — Hoãn (ngoài phạm vi C++)

- src/tracker/ukf.py::initiate tạo covariance local rồi ghi p_vel/omega/gamma vào self.ukf.P, sau đó self.ukf.P=_enforce_spd(covariance) ghi đè các thành phần đó bằng floor thay vì intended variance.
- Gán các phương sai vào đúng local covariance trước commit, xác minh các thành phần init với C++ và mô hình chủ đích.
- Kiểm chứng: vector đường chéo P tại initiate, prediction đầu, sigma reconstruction. Không cố làm C++ giống bản Python lỗi để gọi là parity.

### EVAL-01 — Chuẩn KITTI, class/ignore và tính so sánh của điểm — P1 — Chưa làm

- tools/kitti_to_mot.py gộp Van/Truck thành Car, ghi visibility=1; evaluation/run_trackeval.py remap class theo từng lớp và dùng MotChallenge2DBox, giữ class12 như DontCare.
- Upstream MotChallenge2DBox định nghĩa class12 là reflection và xử lý distractor qua matching; không tự tương đương KITTI DontCare. Ưu tiên Kitti2DBox với nhãn gốc và version pin; custom protocol giữ tên riêng, không gọi điểm đó là benchmark KITTI chuẩn.
- Split theo sequence, không tune trên test. So lớp Car/Pedestrian riêng và audit ignore/truncation/occlusion/min-height, không tăng điểm bằng đổi class mapping hoặc bỏ frame khó.
- Kiểm chứng: fixture ignore và mapping frame/class, evaluator cùng GT protocol trước/sau; lưu manifest/version của run.
- Nguồn: TrackEval upstream KITTI/MOT adapters được dẫn ở kế hoạch.

### EVAL-02 — Liên kết ảnh–frame–GT và metadata thực — P1 — Chưa làm

- Converter cộng frame GT lên 1 nhưng chỉ tạo img1 trống (không copy/link ảnh); seqinfo dùng kích thước/đuôi cố định. Loader lấy frame index từ filename, phụ thuộc bước chuẩn bị ảnh chưa được converter thực hiện.
- Dùng reader KITTI gốc hoặc tạo manifest/conversion đầy đủ, không tự đổi tên ảnh/GT lệch một frame. Lấy resolution/extension/frame count thực, quy định 0-based/1-based theo adapter.
- Loader có fallback gt khi thiếu det, tuy luồng evaluate hiện bỏ qua output_dets bằng _, replay detection tương lai không được vô tình dùng GT thay detector. np.loadtxt hàng đơn/rỗng cũng cần được chuẩn hóa shape ở reader mới.
- Kiểm chứng: frame đầu/cuối và frame không có object, sequence kích thước khác, nguồn bị thiếu frame; không báo benchmark thành công với dữ liệu không đầy đủ.

### EVAL-03 — Runner C++ và phép đo end-to-end có thể tái lập — P1 — Chưa làm

- main C++ chưa xuất tracking results chuẩn để chấm; timing nằm sau cap.read và trước draw/log. Python evaluate cũng đo sau image loading; benchmark_unseen là OpenVINO CPU/crop throughput, không phải Nano end-to-end.
- Bổ sung reader sequence/writer/manifest, giữ source timestamp/frame_id và status từng stage. Tách offline no-drop khỏi live drop, báo latency/queue wait và drop/error counts; warm-up không loại frame khỏi accuracy.
- evaluation/test_yolo_fps.py còn import core.yolo_detector cũ, cần sửa entry point; NMS_THRESHOLD trong main/evaluate Python chưa thực sự truyền vào detector có threshold riêng.
- Kiểm chứng: đủ số frame theo manifest, evaluator nhận kết quả C++ và metric cùng dữ liệu; profiler/benchmark tắt vẽ có cấu hình rõ.

### MODEL-01 — Audit identity data và export ReID trước fine-tuning — P1 — Hoãn (training ngoài phạm vi)

- Notebook train có fallback tập ảnh xe khác, PID suy từ tên file/folder và quét đệ quy, chưa xác minh nhãn đó là identity thật hay có ảnh split test lọt vào train. Không kết luận đã có leakage, nhưng phải có manifest chứng minh split/labels đúng.
- File tên best được lưu sau epoch cuối, chưa có chọn checkpoint theo validation. Calib INT8 dùng những sample đầu trong dataset huấn luyện/augmentation; không lấy kết quả OpenVINO INT8 làm bằng chứng TensorRT Nano.
- Audit PID/domain balance, validation riêng, hard negatives và checkpoint selection. Export eval đúng, manifest opset/normalization/batch; kiểm tra actual ONNX thay vì suy từ notebook (môi trường hiện chưa có onnx parser).
- Kiểm chứng: retrieval same-class và tracking holdout. Mean khoảng cách Người–Xe lớn không chứng minh không thể nhầm identity, đặc biệt xe cùng loại/màu; class đã có hard gating ở Tracker.

### VIS-01 — Giới hạn lifetime trajectories và ảnh render — P2 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- Visualizer C++ giới hạn 30 điểm mỗi ID nhưng map trajectories_ không xóa ID đã biến mất; bộ nhớ có thể tăng theo số ID tích lũy. Bổ sung TTL/active-ID prune và reset sequence.
- Output worker chỉ nhận snapshot/ảnh có ownership; không vẽ lên ảnh còn dùng CMC/upload/ReID. Queue có giới hạn, bỏ render nếu chậm nhưng không bỏ state commit.
- Kiểm chứng: sequence dài/nhiều ID và reset, memory ổn định; headless thực sự bỏ draw, không chỉ comment imshow.

### BUILD-01 — Hỗ trợ kernel CUDA và cấu hình production rõ — P1 — Đang làm (đã sửa mã một phần; chờ nghiệm thu Nano)

- CMake hiện LANGUAGES CXX và glob *.cpp, chưa compile .cu; target_link_libraries chưa thêm CUDA runtime dù đã include CUDA. Thêm CUDA target/link cudart và architecture sm53 bằng cách được toolchain Nano hỗ trợ, kiểm tra link thực.
- Cờ CPU aarch64 đang mặc định Cortex-A57 cho mọi ARM64; chọn theo target. Production bật TensorRT mà thiếu SDK phải fail configure, Dummy thành lựa chọn phát triển rõ ràng.
- build.sh dùng cwd và -j4 cố định, ví dụ đường weights chưa thống nhất; lấy script dir, job theo RAM và config path rõ. Không lấy swap làm giải pháp hiệu năng runtime.
- Kiểm chứng: build host tests và build/link GPU trên SDK đích, in capability/config lúc chạy; không sửa các file người dùng đang thay đổi ngoài phạm vi patch có chủ đích.

### SYS-05 — Đồng bộ frame/time/ownership xuyên CPU–CUDA — P1 — Chưa làm

- Thêm FrameMeta/FrameSlot/CmcResult/FeatureBatch/InferenceTicket theo kế hoạch. Mọi output có sequence/frame/generation; Tracker single owner, state commit theo thứ tự, mỗi frame predict đúng một lần.
- CMC map giữa hai frame tracking thực đã xử lý. Live drop trước admission cần dt và transform phù hợp; offline benchmark không drop. Sequence switch drain/reset đồng bộ; không reuse slot khi GPU hoặc CPU reader chưa xong.
- CUDA dùng buffer dài hạn và event/dependency cụ thể; không xóa synchronize rồi cho caller đọc output chưa sẵn sàng. Không dùng std::vector/Mat view vượt lifetime ở worker.
- Kiểm chứng: artificial delay/out-of-order, slot reuse, reset khi còn công việc GPU, timestamp gaps và detection batch tail; không stale output/feature hoặc double update.

Kế hoạch triển khai chính nằm tại [JETSON_OPTIMIZATION_PLAN.md](JETSON_OPTIMIZATION_PLAN.md): correctness/evaluator -> baseline -> CUDA preprocess + ReID batch -> overlap/CPU -> tuning chất lượng -> holdout/thermal. Chỉ cập nhật tài liệu trong lượt rà soát này; các mục vẫn Chưa làm.

## Mẫu bổ sung cho file tiếp theo

### MODULE-XX — Tên vấn đề — P? — Chưa làm

- Vị trí: file, hàm, đoạn code.
- Bằng chứng: hành vi quan sát hoặc số đo; phân biệt lỗi đã xác định và giả thuyết cần đo.
- Tác động: tính đúng đắn / thời gian / bộ nhớ / bảo trì.
- Hướng xử lý: thay đổi cụ thể và điều kiện áp dụng.
- Kiểm chứng: tình huống tái hiện, baseline, chất lượng và hiệu năng trước/sau.
- Kết quả/commit: bổ sung khi hoàn thành.

## Tiến độ triển khai C++ ngày 2026-11-08

Đã triển khai các thay đổi nền và đường CUDA/batch/overlap tùy chọn. Chi tiết mã, kiểm chứng và lệnh chạy: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). Chưa có FPS/quality mới trên Nano. High/low association, lazy ReID, CUDA NMS/flow, queues, Google Benchmark, noise dt và tuning chất lượng chưa hoàn thành; Python/training tiếp tục hoãn.
