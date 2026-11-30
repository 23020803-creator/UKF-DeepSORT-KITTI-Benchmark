/**
 * @file Tracker.hpp
 * @brief Khai báo bộ điều phối theo dõi đa mục tiêu qua ba vòng ghép.
 * @details Thứ tự ghép: cascade ReID có gating, IoU/IoM cho track vừa mất dấu, rồi recovery hình học.
 */
#pragma once

#include "core/Track.hpp"
#include "utils/Types.hpp"
#include <vector>
#include <memory>

namespace ukf_deepsort {

/** @brief Chủ sở hữu danh sách track, ID tăng dần và cấu hình dùng chung cho sequence. */
class Tracker {
public:
    /**
     * @brief Lưu cấu hình vòng đời, ngưỡng ghép và FPS nguồn cho các track mới.
     * @param[in] max_age Giới hạn mất dấu và độ sâu cascade.
     * @param[in] n_init Số observation cần để xác nhận track.
     * @param[in] cosine_threshold Cost cosine tối đa ở cascade.
     * @param[in] iou_threshold Cost hình học tối đa, không phải trực tiếp IoU tối thiểu.
     * @param[in] fps FPS nguồn dùng cho UKF, không phải FPS xử lý.
     */
    Tracker(int max_age = 30, int n_init = 3, double cosine_threshold = 0.42, double iou_threshold = 0.7, double fps = 10.0);

    /**
     * @brief Cập nhật một frame theo thứ tự và thực hiện ba vòng association.
     * @param[in] detections Detection ảnh gốc kèm feature ReID.
     * @param[in] img_w Chiều rộng ảnh theo pixel.
     * @param[in] img_h Chiều cao ảnh theo pixel.
     * @param[in] H_camera Transform từ frame trước sang hiện tại; rỗng để bỏ bù camera.
     * @param[in] frame_idx Hiện chưa dùng trong update(); chỉ số xuất do get_results() nhận.
     */
    void update(const std::vector<Detection>& detections, int img_w, int img_h, const cv::Mat& H_camera = cv::Mat(), int frame_idx = 0);

    /**
     * @brief Lấy kết quả các track đã xác nhận, có thể chỉ lấy track vừa được quan sát.
     * @param[in] only_detected Chỉ lấy track có time_since_update bằng 0 nếu true.
     * @param[in] frame_idx Chỉ số frame gắn vào kết quả; không lưu trạng thái ở hàm này.
     * @return Bản sao danh sách kết quả; confidence hiện là placeholder 1.0.
     */
    std::vector<TrackResult> get_results(bool only_detected = true, int frame_idx = 0) const;

    /** @brief Xóa toàn bộ track và cấp lại ID từ 1 cho sequence mới. */
    void reset();

    /** @brief Lấy tham chiếu chỉ đọc đến danh sách track do tracker sở hữu. */
    inline const std::vector<std::unique_ptr<Track>>& tracks() const { return tracks_; }

private:
    int max_age_{30}; ///< Giới hạn mất dấu theo số frame và độ sâu cascade.
    int n_init_{3}; ///< Cấu hình xác nhận truyền vào mỗi Track mới.
    double cosine_threshold_{0.42}; ///< Cost cosine tối đa được chấp nhận.
    double iou_threshold_{0.7}; ///< Cost hình học tối đa, không phải IoU tối thiểu.
    double fps_{10.0}; ///< FPS nguồn để khởi tạo dt UKF.
    int next_id_{1}; ///< ID kế tiếp; reset sequence đưa về 1.

    std::vector<std::unique_ptr<Track>> tracks_; ///< Tracker sở hữu và thu hồi toàn bộ các track.
};

}
