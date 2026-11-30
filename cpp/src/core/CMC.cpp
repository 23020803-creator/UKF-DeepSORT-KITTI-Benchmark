/**
 * @file CMC.cpp
 * @brief Ước lượng chuyển động camera bằng Lucas–Kanade và RANSAC.
 * @details Lưu ảnh xám và điểm của frame trước; trả transform đồng nhất khi chưa có ước lượng dùng được.
 */
#include "core/CMC.hpp"
#include <opencv2/calib3d.hpp>
#include <algorithm>

namespace ukf_deepsort {

/** @brief Khởi tạo giới hạn điểm và tỷ lệ thu nhỏ ảnh cho CMC. */
SparseOpticalFlowCMC::SparseOpticalFlowCMC(int max_corners, double quality_level, double min_distance, double scale_factor)
    : max_corners_(max_corners), quality_level_(quality_level), min_distance_(min_distance), scale_factor_(scale_factor) {}

/** @brief Xóa ảnh xám và điểm lưu khi bắt đầu sequence mới. */
void SparseOpticalFlowCMC::reset() {
    prev_gray_.release();
    prev_pts_.clear();
}

/** @brief Bổ sung góc ảnh ngoài vùng đã có điểm và cập nhật danh sách điểm lưu. */
void SparseOpticalFlowCMC::extract_new_pts(const cv::Mat& gray_img, const std::vector<cv::Point2f>& existing_pts) {
    cv::Mat mask = cv::Mat::ones(gray_img.size(), CV_8U) * 255;

    // Mask bỏ 20% đáy ảnh theo giả định nắp capo; cần cân nhắc với camera khác.
    int hood_y = static_cast<int>(gray_img.rows * 0.8);
    mask(cv::Rect(0, hood_y, gray_img.cols, gray_img.rows - hood_y)).setTo(0);

    // Không lấy thêm góc quá gần các điểm đang có.
    for (const auto& pt : existing_pts) {
        cv::circle(mask, pt, static_cast<int>(min_distance_), 0, -1);
    }

    int needed = (existing_pts.empty()) ? max_corners_ : (max_corners_ - static_cast<int>(existing_pts.size()));
    if (needed > 0) {
        std::vector<cv::Point2f> new_pts;
        cv::goodFeaturesToTrack(gray_img, new_pts, needed, quality_level_, min_distance_, mask);

        if (existing_pts.empty()) {
            prev_pts_ = new_pts;
        } else {
            prev_pts_ = existing_pts;
            prev_pts_.insert(prev_pts_.end(), new_pts.begin(), new_pts.end());
        }
    } else {
        prev_pts_ = existing_pts;
    }
}

/** @brief Ước lượng transform từ frame trước sang frame hiện tại và lưu trạng thái mới. */
cv::Mat SparseOpticalFlowCMC::apply(const cv::Mat& current_frame) {
    // Transform đồng nhất là fallback cho frame đầu hoặc khi không đủ dữ liệu.
    cv::Mat H = cv::Mat::eye(2, 3, CV_64F);
    if (current_frame.empty()) return H;

    cv::Mat small_frame, curr_gray;
    cv::resize(current_frame, small_frame, cv::Size(), scale_factor_, scale_factor_);
    cv::cvtColor(small_frame, curr_gray, cv::COLOR_BGR2GRAY);

    // Không chạy optical flow giữa hai ảnh khác kích thước hoặc hai sequence.
    if (prev_gray_.empty() || prev_gray_.size() != curr_gray.size()) {
        extract_new_pts(curr_gray);
        prev_gray_ = curr_gray;
        return H;
    }

    if (!prev_pts_.empty()) {
        std::vector<cv::Point2f> curr_pts;
        std::vector<uchar> status;
        std::vector<float> err;

        // Theo dõi các điểm ảnh trước sang ảnh hiện tại bằng Lucas–Kanade đa tầng.
        cv::calcOpticalFlowPyrLK(prev_gray_, curr_gray, prev_pts_, curr_pts, status, err);

        std::vector<cv::Point2f> valid_prev, valid_curr;
        for (size_t i = 0; i < status.size(); ++i) {
            if (status[i] == 1) {
                valid_prev.push_back(prev_pts_[i]);
                valid_curr.push_back(curr_pts[i]);
            }
        }

        if (valid_prev.size() >= 4) {
            std::vector<uchar> inliers;
            // RANSAC loại ngoại lai trước khi ước lượng phép affine gần dạng similarity.
            cv::Mat H_est = cv::estimateAffinePartial2D(valid_prev, valid_curr, inliers, cv::RANSAC);
            if (!H_est.empty() && H_est.rows == 2 && H_est.cols == 3) {
                if (!cv::checkRange(H_est) || cv::countNonZero(inliers) < 4) {
                    prev_pts_.clear(); prev_gray_ = curr_gray; return H;
                }
                H_est.convertTo(H, CV_64F);

                // Đổi H về ảnh gốc bằng S·H·S⁻¹; tỷ lệ hai trục có thể lệch do làm tròn.
                double sx = double(current_frame.cols) / curr_gray.cols;
                double sy = double(current_frame.rows) / curr_gray.rows;
                H.at<double>(0, 1) *= sx/sy;
                H.at<double>(1, 0) *= sy/sx;
                H.at<double>(0, 2) *= sx;
                H.at<double>(1, 2) *= sy;

                std::vector<cv::Point2f> inlier_pts;
                for (size_t i = 0; i < inliers.size(); ++i) {
                    if (inliers[i]) {
                        inlier_pts.push_back(valid_curr[i]);
                    }
                }
                prev_pts_ = inlier_pts;
            } else {
                prev_pts_.clear();
            }
        } else {
            prev_pts_.clear();
        }
    }

    // Bổ sung điểm khi số điểm còn lại dưới 40% giới hạn cấu hình.
    int min_pts_thresh = static_cast<int>(max_corners_ * 0.4);
    if (static_cast<int>(prev_pts_.size()) < min_pts_thresh) {
        extract_new_pts(curr_gray, prev_pts_);
    }

    prev_gray_ = curr_gray;
    return H;
}

}
