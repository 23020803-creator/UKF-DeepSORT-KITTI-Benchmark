# So sánh CPU và CUDA preprocessing

Nguồn: hai cặp `baseline-timings.csv`/`baseline-tracks.csv` và `cuda-timings.csv`/`cuda-tracks.csv` từ Downloads. Chi tiết số liệu trong [cuda_comparison.json](cuda_comparison.json). Không sửa runtime trong lượt phân tích này.

## Phạm vi và tính nhất quán lượt đo

Mỗi timing có 154 frame; loại 10 frame warmup, còn 144 frame. Theo CSV CUDA, mean frame_work sau warmup là **92,7087 ms**, không phải 91,7467 ms của ảnh chụp trước đó. Mean toàn bộ CSV CUDA là 104,9712 ms, cũng khác 101,339 ms của ảnh. Không ghép hai nguồn thành cùng một lượt đo; báo cáo này ưu tiên CSV.

FPS tính bằng nghịch đảo mean frame_work: CPU khoảng 9,29; CUDA khoảng 10,79; tăng khoảng **16,16%**. Đây không thay thế wall_fps ghi trực tiếp trong log, vì phạm vi timing không hoàn toàn giống nhau.

## Thành phần sau warmup

| Thành phần | CPU (ms) | CUDA (ms) | Ghi nhận |
|---|---:|---:|---|
| YOLO | 76,007 | 64,412 | Giảm 11,594 ms, còn chiếm 69,48% tổng |
| ReID | 19,618 | 15,511 | Giảm 4,107 ms, còn chiếm 16,73% |
| CMC | 7,969 | 7,927 | Gần như không đổi, chiếm 8,55% |
| Upload frame | ~0 | 0,970 | Chi phí mới khi dùng ảnh GPU chung |
| Đọc video | 3,193 | 3,111 | Dao động nhỏ |
| Tracker/lấy kết quả | 0,796 | 0,693 | Có thay đổi kết quả tracking, không quy toàn bộ cho tối ưu tính toán |
| Output/draw | 0,103 | 0,083 | Chi phí nhỏ |
| Tổng frame_work | 107,687 | 92,709 | Giảm 14,978 ms, khoảng 13,91% latency |

YOLO/ReID là thời gian module gồm preprocess, suy luận/copy và hậu xử lý tương ứng, không phải chỉ GPU compute. Hai lượt có số detection khác nhẹ nên không quy mọi mức giảm cho riêng kernel preprocessing.

P95 toàn frame giảm 129,768 → **108,752 ms**; max giảm 152,595 → **115,711 ms**. Số frame vượt 100 ms giảm 96/144 → **35/144 (24,3%)**. CUDA đã cải thiện cả trung bình và đuôi latency, nhưng vẫn chưa bảo đảm mọi frame đáp ứng nguồn 10 FPS.

## Đối chiếu tracking giữa hai đường xử lý

- Sau warmup có tổng 508 detection ở baseline và 505 ở CUDA. Số detection khác ở 7 frame: 62, 82, 86, 105, 122, 134, 142.
- Baseline có 476 observation và 18 ID được xuất; CUDA có 468 observation và 19 ID. CUDA không có cặp (frame,ID) trùng, bbox kích thước không dương hoặc số không hữu hạn.
- ID số học không phải định danh vật thể dùng chung giữa hai lần chạy. Không dùng chênh bbox của cùng số ID để kết luận CUDA làm lệch hàng trăm pixel hoặc làm sai class.
- Đối chiếu theo từng frame và class bằng assignment tối đa số cặp IoU≥0.5 rồi tối đa tổng IoU: có **463 cặp**, baseline còn 13 observation không ghép, CUDA còn 5. IoU mean **0,988**, median **0,996**. Sai khác trung bình từng thành phần x/y/w/h khoảng **0,249 pixel** trên các cặp đã ghép; kết quả này có điều kiện theo ngưỡng ghép và không bao gồm observation không ghép.
- Chuỗi association ID giữa hai lượt cũng khác. Bbox hình học phần lớn gần nhau không chứng minh IDF1/HOTA không giảm; cần test preprocess/feature, overlay và ground truth.

## Dư địa và thứ tự thử

1. Kiểm `cuda_preprocess_tests` đã PASS, rồi dùng cùng binary CUDA chạy cả CPU và GPU preprocessing để giảm khác biệt do build; mỗi cấu hình ít nhất ba lượt, giữ power/clock/input/config và lưu file riêng.
2. Thử `--cmc-overlap` trên batch 1. Nếu che toàn bộ 7,927 ms CMC mà các phần khác không đổi và không có overhead, giới hạn lý tưởng theo frame_work là **84,782 ms (~11,79 FPS)**. Không coi đây là số đo. Tiếp đó thử `--opencv-threads 1` riêng để kiểm tranh chấp CPU; không mặc định ít luồng luôn nhanh hơn.
3. Build engine ReID dynamic mới, kiểm batch parity, so batch 1/2/4 trên cùng artifact. Batch giúp cảnh đông; ở CUDA, ReID khoảng 9,37 ms với 2 detection và 30,81 ms với 8 detection. Nếu giả sử loại toàn bộ ReID mà phần khác không đổi, giới hạn là **77,197 ms (~12,95 FPS)**; batching thực tế không thể đạt lợi ích bằng loại toàn bộ module.
4. Trace YOLO bằng NVTX/Nsight để tách preprocess, copy, inference và decode/NMS. Giữ detector 64,412 ms thì riêng detector đã giới hạn dưới 15,53 FPS khi giả sử mọi phần khác bằng 0. Mục tiêu 20 FPS cần giảm cả phần detector, hoặc thay chính sách tần suất detection và chấm lại chất lượng. Không tính prediction-only FPS như FPS full detection.
5. Chưa ưu tiên Hungarian/UKF, output hay upload cho FPS: các phần này đang nhỏ hơn YOLO và ReID nhiều lần. Không giảm ngưỡng, bỏ CMC hoặc đổi resolution trước khi có phép đánh giá chất lượng tương ứng.

Lượt tiếp theo cần lưu `cuda-overlap-timings.csv` và `cuda-overlap-tracks.csv`, giữ batch 1 và các engine hiện có để đo riêng lợi ích overlap.
