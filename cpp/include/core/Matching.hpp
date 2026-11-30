/**
 * @file Matching.hpp
 * @brief Khai báo chi phí ngoại hình, hình học và phép ghép Hungarian.
 * @details Hàng tương ứng track, cột tương ứng detection; chỉ số kết quả là chỉ số cục bộ của các danh sách truyền vào.
 */
#pragma once

#include "core/Track.hpp"
#include "utils/Types.hpp"
#include <vector>
#include <utility>

namespace ukf_deepsort {

namespace matching {

/**
 * @brief Tính cost 1 − cosine cho từng cặp track/detection có feature hợp lệ.
 * @param[in] tracks Danh sách track không sở hữu, quyết định thứ tự hàng.
 * @param[in] detections Detection có feature chuẩn hóa L2, quyết định thứ tự cột.
 * @return Ma trận cost; feature lỗi giữ cost mặc định 1, danh sách rỗng cho ma trận rỗng.
 */
std::vector<std::vector<double>> compute_cosine_distance(
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections
);

/**
 * @brief Tính cost hình học bằng IoU, có tăng điểm bằng IoM đối xứng khi IoM > 0.8.
 * @param[in] tracks Track cung cấp bbox UKF dự đoán.
 * @param[in] detections Detection cung cấp bbox quan sát.
 * @param[in] img_w Chiều rộng ảnh, hiện không dùng trong phép tính này.
 * @param[in] img_h Chiều cao ảnh, hiện không dùng trong phép tính này.
 * @return Ma trận cost 1 − overlap; IoM đối xứng dùng diện tích nhỏ hơn.
 */
std::vector<std::vector<double>> compute_iou_matrix(
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections,
    int img_w,
    int img_h
);

/**
 * @brief Tính bình phương khoảng cách XYAH có xét covariance dự đoán và nhiễu đo.
 * @param[in] tracks Track có mean/covariance dự đoán hợp lệ.
 * @param[in] detections Detection ở cùng hệ tọa độ ảnh gốc.
 * @return Ma trận D²; cặp không tính được giữ giá trị loại 1e5.
 */
std::vector<std::vector<double>> compute_mahalanobis_distance(
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections
);

/**
 * @brief Chặn cặp sai lớp/vượt ngưỡng rồi giải Hungarian và trả các chỉ số cục bộ.
 * @param[in,out] cost_matrix Ma trận hàng=track/cột=detection; bị sửa để gate cặp.
 * @param[in] tracks Danh sách track của ma trận.
 * @param[in] detections Danh sách detection của ma trận.
 * @param[in] max_distance Cost tối đa chấp nhận, hữu hạn trong [0,1e5).
 * @param[out] matches Cặp chỉ số cục bộ (track, detection) được chấp nhận.
 * @param[out] unmatched_tracks Chỉ số cục bộ track chưa ghép.
 * @param[out] unmatched_detections Chỉ số cục bộ detection chưa ghép.
 * @pre Caller truyền ma trận đúng kích thước và ngưỡng hợp lệ; hàm hiện chưa tự kiểm tra toàn bộ hợp đồng này.
 */
void linear_assignment(
    std::vector<std::vector<double>>& cost_matrix,
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections,
    double max_distance,
    std::vector<std::pair<int, int>>& matches,
    std::vector<int>& unmatched_tracks,
    std::vector<int>& unmatched_detections
);

}

}
