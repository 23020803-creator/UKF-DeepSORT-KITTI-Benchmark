/**
 * @file Types.hpp
 * @brief Định nghĩa bbox, detection, trạng thái track, 6 lớp giao thông và kết quả theo dõi.
 * @details BBox dùng tọa độ liên tục TLWH theo pixel. 6 lớp giao thông chuẩn hóa: 0 Person, 1 Bicycle, 2 Car, 3 Motorbike, 4 Bus, 5 Truck; feature rỗng biểu thị chưa có embedding hợp lệ.
 */
#pragma once

#include <vector>
#include <string>
#include <algorithm>

namespace ukf_deepsort {

/** @brief Ánh xạ mã lớp COCO (80 lớp) sang 6 lớp giao thông chuẩn hóa (0..5), hoặc -1 nếu không thuộc 6 lớp. */
inline int coco_to_traffic_class(int coco_cls) {
    switch (coco_cls) {
        case 0: return 0; // person -> Person
        case 1: return 1; // bicycle -> Bicycle
        case 2: return 2; // car -> Car
        case 3: return 3; // motorcycle -> Motorbike
        case 5: return 4; // bus -> Bus
        case 7: return 5; // truck -> Truck
        default: return -1;
    }
}

/** @brief Lấy tên hiển thị của 6 lớp giao thông chuẩn hóa (0..5). */
inline std::string traffic_class_name(int class_id) {
    switch (class_id) {
        case 0: return "Person";
        case 1: return "Bicycle";
        case 2: return "Car";
        case 3: return "Motorbike";
        case 4: return "Bus";
        case 5: return "Truck";
        default: return "Class " + std::to_string(class_id);
    }
}

/** @brief Kiểm tra lớp thuộc nhóm phương tiện cơ giới (Car, Motorbike, Bus, Truck). */
inline bool is_vehicle_class(int class_id) {
    return class_id >= 2 && class_id <= 5;
}

/** @brief Lấy nhãn xuất chuẩn KITTI tương ứng với 6 lớp giao thông. */
inline const char* kitti_class_name(int class_id) {
    if (class_id == 1) return "Cyclist";
    return is_vehicle_class(class_id) ? "Car" : "Pedestrian";
}

/** @brief Hộp liên tục TLWH theo pixel; bản thân cấu trúc không tự kiểm tra hay clip. */
struct BBox {
    float x{0.0f}; ///< Tọa độ trái, pixel liên tục.
    float y{0.0f}; ///< Tọa độ trên, pixel liên tục.
    float w{0.0f}; ///< Chiều rộng theo pixel; không tự chặn giá trị lỗi.
    float h{0.0f}; ///< Chiều cao theo pixel; không tự chặn giá trị lỗi.

    /** @brief Khởi tạo bbox theo tọa độ TLWH liên tục tính bằng pixel. */
    BBox() = default;
    /** @brief Khởi tạo bbox theo tọa độ TLWH liên tục tính bằng pixel. */
    BBox(float x_, float y_, float w_, float h_) : x(x_), y(y_), w(w_), h(h_) {}

    /** @brief Lấy tọa độ trái của hộp theo pixel. */
    inline float x1() const { return x; }
    /** @brief Lấy tọa độ trên của hộp theo pixel. */
    inline float y1() const { return y; }
    /** @brief Lấy tọa độ phải liên tục x + w, chưa clip theo ảnh. */
    inline float x2() const { return x + w; }
    /** @brief Lấy tọa độ dưới liên tục y + h, chưa clip theo ảnh. */
    inline float y2() const { return y + h; }
    /** @brief Tính diện tích hộp; kích thước không dương cho diện tích 0. */
    inline float area() const { return (w > 0.0f && h > 0.0f) ? (w * h) : 0.0f; }

    /** @brief Lấy hoành độ tâm hộp theo pixel. */
    inline float cx() const { return x + w * 0.5f; }
    /** @brief Lấy tung độ tâm hộp theo pixel. */
    inline float cy() const { return y + h * 0.5f; }
    /** @brief Lấy tỷ lệ rộng/cao; chiều cao quá nhỏ dùng giá trị dự phòng 1. */
    inline float aspect_ratio() const { return (h > 1e-4f) ? (w / h) : 1.0f; }
};

/** @brief Detection COCO kèm feature 256 chiều; feature rỗng nghĩa là chưa có embedding hợp lệ. */
struct Detection {
    BBox bbox; ///< BBox TLWH trong hệ tọa độ ảnh gốc.
    float conf{0.0f}; ///< Score detector, chưa phải xác suất nhận dạng ID.
    int class_id{0}; ///< Mã COCO: 0 là người, 2 là xe.
    std::vector<float> feature; ///< Embedding 256 chiều chuẩn hóa L2; rỗng nếu chưa có feature hợp lệ.

    /** @brief Khởi tạo detection với bbox, score, class và feature tùy chọn. */
    Detection() = default;
    /** @brief Khởi tạo detection với bbox, score, class và feature tùy chọn. */
    Detection(const BBox& b, float c, int cls, const std::vector<float>& feat = {})
        : bbox(b), conf(c), class_id(cls), feature(feat) {}
};

/** @brief Trạng thái vòng đời; thời điểm chuyển do Track quản lý. */
enum class TrackState {
    TENTATIVE = 1, ///< Track mới, chưa đủ observation xác nhận.
    CONFIRMED = 2, ///< Track đã đạt ngưỡng xác nhận.
    DELETED   = 3 ///< Track được đánh dấu để tracker thu hồi.
};

/** @brief Kết quả nội bộ cho writer/visualizer; chưa phải một dòng MOT/KITTI đã serialize. */
struct TrackResult {
    int frame_idx{0}; ///< Chỉ số frame nội bộ; writer KITTI chuyển từ 1-based sang 0-based.
    int track_id{0}; ///< ID của quỹ đạo trong sequence.
    int class_id{0}; ///< Mã COCO: 0 là người, 2 là xe.
    BBox bbox; ///< BBox TLWH trong hệ tọa độ ảnh gốc.
    float conf{1.0f}; ///< Confidence nội bộ; get_results() hiện điền placeholder 1.0.

    /** @brief Khởi tạo kết quả track cho một frame và định dạng xuất do caller chọn. */
    TrackResult() = default;
    /** @brief Khởi tạo kết quả track cho một frame và định dạng xuất do caller chọn. */
    TrackResult(int frame, int id, int cls, const BBox& b, float c = 1.0f)
        : frame_idx(frame), track_id(id), class_id(cls), bbox(b), conf(c) {}
};

}
