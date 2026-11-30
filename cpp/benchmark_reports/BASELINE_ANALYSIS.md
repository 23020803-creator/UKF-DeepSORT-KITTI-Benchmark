# Phân tích baseline trên Jetson Nano

Nguồn: `baseline-timings.csv` và `baseline-tracks.csv` do người dùng cung cấp từ thư mục Downloads. Số liệu chi tiết được lưu trong [baseline_analysis.json](baseline_analysis.json). Đây là phân tích dữ liệu đã đo, không phải lượt benchmark mới.

Cấu hình theo log đi kèm: YOLO11n/ReID TensorRT, CPU preprocessing (`cuda=0`), ReID batch 1, CMC bật và tuần tự, không vẽ. Không dùng tỷ trọng cũ trong tài liệu migration thay cho số đo thực tế này.

## Phạm vi thống kê

- Có 154 frame liên tục; loại 10 frame gắn cờ warmup, còn 144 frame (11–154).
- Phân vị dùng nội suy tuyến tính tại vị trí `(n−1)×p` trong dãy đã sắp xếp.
- Tỷ trọng = thời gian module trung bình / frame_work trung bình. Cấu hình không overlap nên các module gần cộng được thành tổng.
- Chênh lệch tổng stage với frame_work trung bình khoảng 0,0014 ms, phù hợp overhead giữa các điểm đo.
- frame_work không gồm ghi chính dòng timing/log console. FPS từ nghịch đảo frame_work là ước lượng theo phạm vi này; FPS wall trong log được đo riêng.

## Thời gian sau warmup

| Thành phần | Trung bình (ms) | P95 (ms) | Tỷ trọng |
|---|---:|---:|---:|
| YOLO | 76,007 | 79,470 | 70,58% |
| ReID | 19,618 | 40,318 | 18,22% |
| CMC | 7,969 | 8,294 | 7,40% |
| Đọc video | 3,193 | 3,451 | 2,96% |
| Tracker + lấy kết quả | 0,796 | 1,988 | 0,74% |
| Output/draw | 0,103 | 0,236 | 0,10% |

Upload và CMC wait gần 0 vì các tùy chọn tương ứng chưa bật; không dùng giá trị này để dự báo chi phí upload/overlap khi bật CUDA.

Toàn frame: mean 107,687 ms, median 104,194 ms, P95 129,768 ms; min 87,288 ms, max 152,595 ms. Có 96/144 frame (66,7%) vượt 100 ms. Không cộng P95 từng module để suy ra P95 toàn frame.

`yolo_ms` bao gồm preprocess, copy/inference và decode/NMS; không phải chỉ thời gian kernel TensorRT. `reid_ms` cũng là thời gian toàn extractor gồm crop/preprocess/copy/inference/normalize/scatter. Cần NVTX/Nsight để tách tiếp các phần này.

## Chi phí theo số detection

| Detection/frame | Số frame | ReID trung bình (ms) | Frame trung bình (ms) |
|---:|---:|---:|---:|
| 0 | 2 | 0,001 | 87,513 |
| 1 | 25 | 5,963 | 93,390 |
| 2 | 29 | 11,875 | 99,528 |
| 3 | 28 | 16,183 | 104,159 |
| 4 | 18 | 22,573 | 110,348 |
| 5 | 15 | 27,120 | 116,008 |
| 6 | 9 | 32,656 | 121,422 |
| 7 | 6 | 36,797 | 126,935 |
| 8 | 11 | 44,095 | 132,816 |
| 10 | 1 | 65,620 | 152,595 |

Hồi quy mô tả trên 144 frame: ReID ≈ 0,404 + 5,447×N ms, Pearson r=0,969; toàn frame ≈ 87,631 + 5,685×N ms, r=0,972. Đây là quan hệ quan sát trong clip, không phải mô hình bảo đảm cho cảnh khác. Nhóm 10 detection chỉ có một mẫu.

Frame chậm nhất là 150: 10 detection, 8 track xuất ra, YOLO 74,471 ms, ReID 65,620 ms và tổng 152,595 ms. Không dùng số track thay số detection để giải thích chi phí crop ReID.

YOLO trung bình theo ba đoạn 11–50 / 51–100 / 101–154 lần lượt 75,77 / 76,29 / 75,92 ms. ReID tăng 8,28 / 15,78 / 31,57 ms; số detection trung bình tăng 1,38 / 2,90 / 5,70. Điều này ủng hộ nhận định đoạn cuối chậm hơn chủ yếu do ReID/số đối tượng, chưa có telemetry để kết luận có/không thermal throttling.

## Warmup

Frame đầu mất 1736,213 ms, trong đó YOLO 1674,335 ms. Frame 2–6 vẫn có dao động lớn hơn đoạn ổn định. Cách tách 10 frame đầu có cơ sở từ dữ liệu này; nguyên nhân cụ thể cần trace, không mặc định tất cả là tính toán model hay thời gian deserialize engine.

## Kiểm tra file tracking

- 476 dòng observation, 18 ID được xuất: 7 ID lớp người, 11 ID lớp xe. Không đồng nghĩa có 18 đối tượng ground truth.
- Số dòng mỗi frame khớp cột tracks trong timing; không có cặp (frame,ID) trùng, bbox kích thước không dương hoặc số NaN/Inf.
- Mỗi ID giữ nguyên class; đây là kiểm tra tính nhất quán, không chứng minh không có ID switch cùng class.
- Confidence toàn bộ bằng 1, đúng placeholder hiện tại; không dùng để đánh giá độ tin cậy thực.
- Một số ID có khoảng trống observation: ID 2 có 57 dòng trong khoảng frame 3–114; ID 3 có 79 dòng trong khoảng 3–154. get_results(only_detected=true) không xuất frame chỉ có prediction, nên các khoảng trống chưa đủ chứng minh track đã bị xóa hay bị đổi ID.
- Cần ground truth khớp sequence/frame/class để tính HOTA, IDF1, MOTA, ID switches; cần overlay video để kiểm tra trực quan các ID gián đoạn.

## Thứ tự thử nghiệm tiếp theo

1. Chạy test, sau đó so CPU và CUDA preprocessing trên cùng engine batch 1; xuất timing/tracks riêng. Trace YOLO để tách preprocess, copy, inference và decode/NMS.
2. So CMC tuần tự và overlap trên cùng cấu hình. Giới hạn lý tưởng nếu che hết CMC, không thêm overhead hay tranh chấp CPU: khoảng 99,72 ms/frame, tương đương 10,03 FPS theo frame_work. Không coi đây là FPS đo được hoặc bảo đảm.
3. Build engine ReID dynamic mới, so batch 1/2/4 trên cùng artifact và kiểm cosine/mapping. Đây là hướng trực tiếp giảm độ trễ ở cảnh đông đối tượng, nhưng cần đo RAM và chất lượng.
4. Chưa ưu tiên tối ưu Hungarian/UKF về FPS: toàn tracker hiện chỉ khoảng 0,8 ms trung bình. Các lỗi chất lượng vẫn phải xử lý độc lập với tỷ trọng thời gian.

Nếu giữ YOLO 76 ms và giả sử toàn ReID biến mất với mọi phần khác không đổi, tổng vẫn khoảng 88,07 ms/frame (11,35 FPS). Vì thế batching/lazy ReID đơn lẻ không đủ đưa baseline này lên 20–30 FPS. Muốn đạt mức đó cần giảm đáng kể chi phí detector và xác nhận lại chất lượng; không tự động giảm threshold/resolution hoặc bỏ CMC để đổi lấy FPS.
