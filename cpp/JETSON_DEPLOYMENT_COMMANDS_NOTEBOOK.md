# Sổ Tay Chi Tiết Từng Lệnh Triển Khai Trên Jetson Nano

## Phần 1: Cấu Hình Giao Diện PuTTY Serial Để Không Bị Đè Dòng

stty cols 180 rows 45

// Thiết lập độ rộng khung thiết bị đầu cuối trong nhân Linux thành 180 cột chữ và chiều cao 45 dòng để khớp với cửa sổ PuTTY phóng to trên màn hình máy tính, tránh việc dòng lệnh tự quay đầu ở ký tự thứ 80 và đè lên chữ cũ. //

export COLUMNS=180

// Khai báo biến môi trường số cột hiển thị cho trình vỏ Bash là 180 ký tự. //

export LINES=45

// Khai báo biến môi trường số dòng hiển thị cho trình vỏ Bash là 45 dòng. //

export PS1='\[\e[1;32m\]\W\[\e[0m\]\$ '

// Rút gọn dấu nhắc đầu dòng chỉ hiển thị tên thư mục hiện tại màu xanh lá cây thay vì hiển thị toàn bộ đường dẫn dài gây tốn diện tích nhập lệnh. //

shopt -s checkwinsize

// Bật chế độ tự động kiểm tra và cập nhật lại kích thước khung màn hình của Bash sau mỗi lần thực thi lệnh. //


## Phần 2: Kiểm Tra Ổ Thẻ Nhớ, Bật Bộ Nhớ Ảo Swap Và Mở Khóa Hiệu Năng Tối Đa

df -h /home/jetson/workspace

// Kiểm tra dung lượng tổng, dung lượng đã dùng và dung lượng còn trống của thẻ nhớ microSD được gắn tại thư mục /home/jetson/workspace theo đơn vị Gigabyte dễ đọc. //

sudo swapon /home/jetson/workspace/swapfile

// Kích hoạt tệp bộ nhớ ảo Swap 4 Gigabyte nằm trên thẻ nhớ để hỗ trợ cho bộ nhớ RAM vật lý 4 Gigabyte của Jetson Nano, giúp máy không bị treo khi biên dịch mã nguồn C++ hoặc biên dịch mô hình TensorRT. //

sudo nvpmodel -m 0

// Chuyển chế độ nguồn điện của bo mạch Jetson Nano sang chế độ 0 (chế độ công suất tối đa 10 Watt MAXN), mở khóa toàn bộ 4 nhân vi xử lý ARM Cortex-A57 và xung nhịp tối đa cho nhân đồ họa GPU Maxwell. //

sudo jetson_clocks

// Ép xung nhịp của CPU, GPU và bộ điều khiển bộ nhớ RAM hoạt động cố định ở mức tối đa, ngăn không cho hệ điều hành tự động hạ xung tiết kiệm điện trong lúc đang đo tốc độ xử lý. //

free -h

// Hiển thị bảng thống kê dung lượng bộ nhớ RAM vật lý và bộ nhớ ảo Swap hiện có để xác nhận hệ thống đã nhận đủ 4 Gigabyte RAM và gần 6 Gigabyte Swap. //


## Phần 3: Thiết Lập Kết Nối Mạng Qua Cáp USB Và Tải Mã Nguồn Từ Laptop Sang Jetson Nano

ip -4 addr show

// Liệt kê danh sách các giao diện mạng và địa chỉ IPv4 hiện có trên Jetson Nano để kiểm tra tên cổng mạng cầu nối USB (l4tbr0). //

sudo ip addr add 192.168.137.2/24 dev l4tbr0

// Gán địa chỉ IP tĩnh 192.168.137.2 với mặt nạ mạng 255.255.255.0 cho cổng mạng USB l4tbr0 của Jetson Nano để thông mạng trực tiếp với địa chỉ 192.168.137.1 của máy tính Windows. //

sudo sed -i '/192.168.137.2/d' /opt/nvidia/l4t-usb-device-mode/nv-l4t-usb-device-mode-start.sh

// Xóa các dòng cấu hình địa chỉ IP 192.168.137.2 cũ (nếu có) trong kịch bản khởi động mạng USB của Jetson Nano để tránh việc bị chèn trùng lặp nhiều lần. //

sudo sed -i '/^exit 0/i ip addr add 192.168.137.2/24 dev l4tbr0 2>/dev/null || true' /opt/nvidia/l4t-usb-device-mode/nv-l4t-usb-device-mode-start.sh

// Ghi cố định lệnh gán địa chỉ IP 192.168.137.2 cho cổng l4tbr0 vào tệp khởi động hệ thống của Jetson Nano để mỗi lần bật nguồn máy tự động nhận IP này, cho phép mở PuTTY kết nối thẳng bằng chế độ SSH tới địa chỉ 192.168.137.2 cổng 22 mà không cần dùng cổng Serial COM3 và không bao giờ bị lỗi đè chữ khi dán lệnh dài. //

tail -n 5 /opt/nvidia/l4t-usb-device-mode/nv-l4t-usb-device-mode-start.sh

// Hiển thị 5 dòng cuối cùng của tệp kịch bản khởi động mạng USB để xác nhận lệnh tự động gán địa chỉ IP 192.168.137.2 đã nằm ngay phía trên dòng exit 0. //

ping -c 2 192.168.137.1

// Gửi thử 2 gói tin kiểm tra kết nối từ Jetson Nano về máy tính Windows tại địa chỉ 192.168.137.1 để xác nhận đường truyền mạng qua cáp USB đã thông suốt. //

cd /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark

// Di chuyển vào thư mục gốc của dự án nằm trên ổ thẻ nhớ 64 Gigabyte. //

wget -O update.tar.gz http://192.168.137.1:8080/jetson_6cls_baseline.tar.gz

// Tải gói nén chứa mã nguồn C++ mới và mô hình ONNX từ máy chủ HTTP cổng 8080 trên máy tính Windows về Jetson Nano và lưu thành tệp có tên update.tar.gz. //

tar -xzf update.tar.gz

// Giải nén tệp update.tar.gz theo định dạng nén gzip để cập nhật các tệp mã nguồn C++ mới và tệp mô hình weights/yolo26n_traffic_best.onnx vào đúng các thư mục tương ứng. //

ls -lh /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_best.onnx

// Kiểm tra sự tồn tại và kích thước dung lượng của tệp mô hình yolo26n_traffic_best.onnx sau khi giải nén (kích thước chuẩn khoảng 9.3 Megabyte). //


## Phần 4: Biên Dịch Mô Hình ONNX Sang TensorRT Engine 16-Bit (FP16) Trên Jetson Nano

cd /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark

// Đảm bảo vị trí làm việc hiện tại đang ở thư mục gốc của dự án trước khi gọi công cụ biên dịch TensorRT. //

/usr/src/tensorrt/bin/trtexec --onnx=/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_best.onnx --saveEngine=/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_fp16.engine --fp16

// Chạy công cụ trtexec của NVIDIA TensorRT 8.2 để đọc đồ thị mạng từ tệp yolo26n_traffic_best.onnx, gộp các tầng tính toán, chuyển đổi trọng số sang độ chính xác bán phần 16-bit (FP16) tối ưu riêng cho kiến trúc GPU Maxwell của Jetson Nano, và xuất ra tệp thực thi yolo26n_traffic_fp16.engine. //

ls -lh /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_fp16.engine

// Kiểm tra tệp yolo26n_traffic_fp16.engine đã được tạo ra thành công và xem dung lượng thực tế của tệp sau khi biên dịch. //

/usr/src/tensorrt/bin/trtexec --onnx=/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid.onnx --saveEngine=/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_b8_fp16.engine --fp16 --workspace=512 --minShapes=input:1x3x128x128 --optShapes=input:4x3x128x128 --maxShapes=input:8x3x128x128

// Biên dịch tệp mô hình trích xuất đặc trưng ngoại hình unified_reid.onnx sang TensorRT Engine FP16 có hỗ trợ Dynamic Batch từ 1 đến 8 đối tượng (tối ưu cho lô 4 đối tượng, giới hạn bộ nhớ tạm builder ở 512 MiB) và lưu thành tệp unified_reid_b8_fp16.engine để phục vụ chạy ReID theo lô (--reid-batch 4). //

ls -lh /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_b8_fp16.engine

// Kiểm tra tệp unified_reid_b8_fp16.engine đã được tạo ra thành công và xem dung lượng của tệp trên đĩa. //


## Phần 5: Biên Dịch Mã Nguồn C++17 Và Nhân Tiền Xử Lý CUDA

export PATH=/usr/local/cuda/bin:$PATH

// Thêm thư mục chứa trình biên dịch CUDA nvcc (/usr/local/cuda/bin) vào biến đường dẫn hệ thống PATH để CMake có thể gọi trình biên dịch GPU. //

export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

// Thêm thư mục chứa các thư viện liên kết động của CUDA 10.2 (/usr/local/cuda/lib64) vào biến LD_LIBRARY_PATH để chương trình tìm thấy thư viện khi biên dịch và chạy. //

mkdir -p /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build

// Tạo thư mục chứa các tệp biên dịch tại đường dẫn cpp/build (cờ -p giúp không báo lỗi nếu thư mục này đã tồn tại từ trước). //

cd /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build

// Di chuyển vào bên trong thư mục cpp/build để thực hiện cấu hình CMake và biên dịch. //

cmake -DCMAKE_BUILD_TYPE=Release -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda -DENABLE_CUDA_PREPROCESS=ON /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp

// Chạy CMake để kiểm tra thư viện OpenCV, Eigen3, TensorRT, CUDA và sinh ra tệp Makefile ở chế độ tối ưu hóa tốc độ cao nhất (Release), chỉ định đường dẫn gốc của bộ công cụ CUDA tại /usr/local/cuda và bật biên dịch thư viện tiền xử lý ảnh trên GPU (ENABLE_CUDA_PREPROCESS=ON). //

make -j2

// Biên dịch toàn bộ mã nguồn C++17 và mã nguồn CUDA song song trên 2 luồng vi xử lý để tạo ra tệp chương trình thực thi ukf_deepsort và các tệp kiểm thử tự động. //


## Phần 6: Chạy Kiểm Thử Đơn Vị Và Chạy Pipeline Thu Thập Dữ Liệu Cơ Sở 6 Lớp Giao Thông

cd /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp

// Di chuyển về thư mục cpp để chạy chương trình và lưu các tệp kết quả đo đạc. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/portable_tests

// Chạy bộ kiểm thử độc lập để xác nhận thuật toán ghép cặp Hungarian, hàm kiểm tra hộp bao và bảng ánh xạ 6 lớp giao thông hoạt động chính xác 100 phần trăm. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/core_tests

// Chạy bộ kiểm thử lõi để xác nhận bộ lọc phi tuyến UKF CTRV, bù chuyển động camera CMC và vòng đời quản lý quỹ đạo Track hoạt động chính xác. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/cuda_preprocess_tests

// Chạy bộ kiểm thử đối chiếu kết quả tiền xử lý ảnh bằng GPU CUDA với kết quả chuẩn của thư viện OpenCV trên CPU để đảm bảo sai số mức điểm ảnh nằm trong ngưỡng cho phép. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/reid_batch_tests /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_b8_fp16.engine 4

// Chạy bộ kiểm thử đối chiếu kết quả trích xuất đặc trưng ReID khi chạy theo lô 4 đối tượng (batch=4) với khi chạy từng đối tượng đơn lẻ (batch=1) trên cùng tệp unified_reid_b8_fp16.engine để xác nhận độ tương đồng Cosine giữa hai chế độ đạt trên 0.9999. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/ukf_deepsort /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/kitti_0000.mp4 /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_fp16.engine /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_fp16.engine --timings /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cpu-timings.csv --tracks /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cpu-tracks.csv --kitti /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cpu-kitti.txt --mot-car /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cpu-car.txt --mot-person /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cpu-person.txt

// Chạy pipeline theo dõi đa đối tượng với mô hình YOLO26n 6 lớp mới ở chế độ tiền xử lý CPU mặc định trên video kitti_0000.mp4 và xuất đầy đủ bảng thời gian xử lý từng khâu, bảng tọa độ quỹ đạo, tệp kết quả chuẩn KITTI và tệp kết quả chuẩn MOT16 cho xe và người. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/ukf_deepsort /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/kitti_0000.mp4 /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_fp16.engine /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_fp16.engine --cuda-preprocess --timings /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda-timings.csv --tracks /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda-tracks.csv --kitti /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda-kitti.txt --mot-car /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda-car.txt --mot-person /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda-person.txt

// Chạy pipeline theo dõi đa đối tượng với mô hình YOLO26n 6 lớp mới ở chế độ tiền xử lý ảnh trực tiếp trên GPU CUDA (--cuda-preprocess) với ReID chạy từng đối tượng (batch=1) trên cùng video kitti_0000.mp4 để so sánh tốc độ FPS và độ trễ với chế độ CPU. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/ukf_deepsort /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/kitti_0000.mp4 /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_fp16.engine /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_b8_fp16.engine --cuda-preprocess --reid-batch 4 --timings /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda_b4-timings.csv --tracks /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda_b4-tracks.csv --kitti /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda_b4-kitti.txt --mot-car /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda_b4-car.txt --mot-person /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/yolo26_6cls_cuda_b4-person.txt

// Chạy pipeline theo dõi đa đối tượng với mô hình YOLO26n 6 lớp kết hợp tiền xử lý ảnh trên GPU CUDA (--cuda-preprocess) và trích xuất đặc trưng ReID theo lô 4 đối tượng cùng khung hình (--reid-batch 4 trên tệp unified_reid_b8_fp16.engine) để giảm độ trễ ReID ở các khung hình đông phương tiện. //

/home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/build/ukf_deepsort /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/kitti_0000.mp4 /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/yolo26n_traffic_fp16.engine /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/weights/unified/unified_reid_b8_fp16.engine --cuda-preprocess --reid-batch 4 --output /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp/kitti0000_result.mp4

// Chạy pipeline với cấu hình tối ưu (--cuda-preprocess và --reid-batch 4) kèm cờ --output để vẽ hộp bao, nhãn lớp, quỹ đạo chuyển động và ghi thành tệp video kết quả kitti0000_result.mp4. //


## Phần 7: Truyền Các Tệp Kết Quả CSV Và TXT Từ Jetson Nano Về Lại Laptop Để Phân Tích

cd /home/jetson/workspace/UKF-DeepSORT-KITTI-Benchmark/cpp

// Di chuyển vào thư mục cpp nơi chứa các tệp kết quả .csv và .txt vừa chạy xong. //

python3 -m http.server 8080

// Mở máy chủ HTTP cổng 8080 ngay trên Jetson Nano để máy tính Windows có thể tải các tệp kết quả về qua địa chỉ http://192.168.137.2:8080/ (nhấn tổ hợp phím Ctrl + C khi muốn dừng máy chủ này). //


## Phần 8: Tắt Bo Mạch Jetson Nano An Toàn Khi Kết Thúc Phiên Làm Việc

sudo poweroff

// Đóng toàn bộ các tiến trình, đồng bộ dữ liệu đang ghi dở xuống thẻ nhớ microSD và tắt nguồn hệ điều hành Ubuntu an toàn trước khi rút dây nguồn điện khỏi bo mạch Jetson Nano. //
