# Kế hoạch Học lại Kiến thức Dự án UKF-DeepSORT (Jetson Nano)

Mục tiêu: Làm chủ hoàn toàn mã nguồn C++17/CUDA/TensorRT, hiểu sâu kiến trúc YOLO qua các thế hệ, và nắm vững bản chất toán học của Kalman Filter -> UKF.

---

## Module 1: C++17 thực chiến & Kiến trúc hệ thống (Từ C cơ bản lên code dự án)
- [x] **Bài 1.1 — Class nâng cao & `const`-correctness:** `struct` vs `class`, default member initializer (`{}`), constructor & initializer list, `explicit`, `= default`, `const T&` và hàm `const` (`include/utils/Types.hpp`, `include/core/UKF.hpp`).
- [x] **Bài 1.2 — RAII & Quản lý tài nguyên:** `std::unique_ptr`, Destructor giải phóng bộ nhớ GPU/TensorRT, cấm copy `= delete` (`include/models/TrtEngine.hpp`, `include/core/Tracker.hpp`).
- [ ] **Bài 1.3 — STL, `Eigen` & `OpenCV`:** `std::vector`, `std::pair`, `using` alias, `constexpr`, `namespace`, ma trận cố định `Eigen::Matrix` vs `cv::Mat` (`include/core/UKF.hpp`, `include/core/Matching.hpp`).
- [ ] **Bài 1.4 — Build & GPU Pipeline:** Đọc hiểu `CMakeLists.txt`, Host vs Device memory, `cudaStream_t`, và kernel tiền xử lý (`src/models/CudaPreprocess.cu`).

---

## Module 2: YOLO — Tiến hóa kiến trúc từ đơn giản đến phức tạp
- [ ] **Bài 2.1 — Nền tảng Object Detection & YOLOv1:** Chia lưới $S \times S$, dự đoán trực tiếp BBox + Confidence + Class, hàm Loss của YOLO và nhược điểm với vật thể nhỏ.
- [ ] **Bài 2.2 — YOLOv2 & YOLOv3:** Anchor Boxes (dự đoán offset), Backbone Darknet-53 & Neck FPN (dự đoán đa tỷ lệ 3 scale).
- [ ] **Bài 2.3 — YOLOv4 & YOLOv5:** CSPDarknet, PANet, Mosaic augmentation, CIoU Loss.
- [ ] **Bài 2.4 — YOLO thế hệ mới (Anchor-free & Decoupled Head):** Giải mã cấu trúc tensor `[1, 84, 8400]` ($80\times80 + 40\times40 + 20\times20$).
- [ ] **Bài 2.5 — Ánh xạ vào code Jetson Nano:** Letterbox + chuẩn hóa (`CudaPreprocess.cu`), suy luận TensorRT (`TrtEngine.hpp`), decode + NMS (`YoloDetector.hpp`).

---

## Module 3: Kalman Filter -> UKF — Đào sâu bản chất toán học từ 1D
- [ ] **Bài 3.1 — Kalman Filter 1 chiều (1D KF):** Kết hợp 2 phân phối Gaussian, 5 phương trình Predict/Update, ý nghĩa trực giác của Kalman Gain $K$.
- [ ] **Bài 3.2 — Kalman Filter nhiều chiều:** Vector trạng thái, ma trận $F, H, P$ (tương quan chéo), Innovation $y$ và Innovation Covariance $S$.
- [ ] **Bài 3.3 — Giới hạn tuyến tính, EKF & Sự ra đời của UKF:** Tại sao chuyển động rẽ (CTRV) làm gãy KF tuyến tính, nhược điểm của EKF (Jacobian), và ý tưởng Unscented Transform với $2n+1$ Sigma Points.
- [ ] **Bài 3.4 — Giải phẫu toán học `TrackUKF`:** State 8 chiều `[cx, cy, a, h, vx, vy, omega, gamma]`, CTRV `transition_function`, trọng số Merwe, Cholesky/trị riêng (`enforce_spd`), giải bằng `LDLT` và công thức Joseph (`UKF.hpp`, `UKF.cpp`).

---

## Module 4: Ghép nối hoàn chỉnh — DeepSORT, Hungarian & CMC
- [ ] **Bài 4.1 — Vòng đời Track:** `Tentative`, `Confirmed`, `Deleted` (`Tracker.hpp`).
- [ ] **Bài 4.2 — Ghép cặp dữ liệu:** Mahalanobis gating, Cosine distance (ReID), IoU/IoM, thuật toán Hungarian (`Matching.hpp`, `Hungarian.cpp`).
- [ ] **Bài 4.3 — Bù chuyển động Camera (CMC):** Biến đổi ma trận $H_{\text{camera}}$ trên trạng thái UKF.
