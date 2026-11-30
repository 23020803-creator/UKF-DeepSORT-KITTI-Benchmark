/**
 * @file CMC.hpp
 * @brief Khai báo bộ ước lượng chuyển động camera bằng optical flow thưa.
 * @details Transform ánh xạ frame trước sang frame hiện tại; tọa độ đầu ra tính trên ảnh gốc.
 */
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace ukf_deepsort {

/** @brief Bộ CMC có trạng thái, lưu ảnh xám/điểm của frame trước; không gọi apply() đồng thời. */
class SparseOpticalFlowCMC {
public:
    /**
     * @brief Khởi tạo giới hạn điểm và tỷ lệ thu nhỏ ảnh cho CMC.
     * @param[in] max_corners Số điểm tối đa cần giữ trên ảnh thu nhỏ.
     * @param[in] quality_level Ngưỡng chất lượng tương đối cho goodFeaturesToTrack.
     * @param[in] min_distance Khoảng cách tối thiểu giữa góc, theo pixel ảnh thu nhỏ.
     * @param[in] scale_factor Tỷ lệ resize trước optical flow; caller truyền giá trị dương phù hợp.
     */
    explicit SparseOpticalFlowCMC(int max_corners = 100,
                                 double quality_level = 0.01,
                                 double min_distance = 30.0,
                                 double scale_factor = 0.35);

    /**
     * @brief Ước lượng transform từ frame trước sang frame hiện tại và lưu trạng thái mới.
     * @param[in] current_frame Ảnh BGR hiện tại; caller giữ ảnh ổn định trong lúc xử lý.
     * @return Transform 2×3 CV_64F trên ảnh gốc; đồng nhất nếu chưa ước lượng được.
     */
    cv::Mat apply(const cv::Mat& current_frame);

    /** @brief Xóa ảnh xám và điểm lưu khi bắt đầu sequence mới. */
    void reset();

private:
    int max_corners_{100}; ///< Số góc tối đa trên ảnh thu nhỏ.
    double quality_level_{0.01}; ///< Ngưỡng chất lượng tương đối của bộ tìm góc.
    double min_distance_{30.0}; ///< Khoảng cách theo pixel ảnh thu nhỏ.
    double scale_factor_{0.35}; ///< Tỷ lệ resize trước ước lượng chuyển động.

    cv::Mat prev_gray_; ///< Ảnh xám thu nhỏ của frame trước.
    std::vector<cv::Point2f> prev_pts_; ///< Điểm trên prev_gray_, không phải tọa độ ảnh gốc.

    /**
     * @brief Bổ sung góc ảnh ngoài vùng đã có điểm và cập nhật danh sách điểm lưu.
     * @param[in] gray_img Ảnh xám thu nhỏ của frame hiện tại.
     * @param[in] existing_pts Điểm còn tốt trên cùng ảnh; mặc định bắt đầu lại.
     * @note Hàm ghi prev_pts_; tham số khoảng cách được tính trên ảnh thu nhỏ.
     */
    void extract_new_pts(const cv::Mat& gray_img, const std::vector<cv::Point2f>& existing_pts = {});
};

}
